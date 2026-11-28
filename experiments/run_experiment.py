# -*- coding: utf-8 -*-
"""实验编排：数据 → 模型预测 → UQ 方法 → 校准 → 评估 → 可视化落盘。

验收设计（对应阶段一/二）：
  - 换数据集只改配置，不改本文件；
  - 同一批 logits/features 落盘后，可用 --reuse-dir 换方法重算，
    不必重新跑 backbone。
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np

from src.config import OUTPUT_DIR, set_seed, resolve_device
from src.logging_utils import setup_logger
from src.data.schema import Sample, write_jsonl, load_samples
from src.data.registry import load_dataset
from src.models import build_model
from src.signals.logits import softmax
from src.signals.entropy import max_prob
from src.uncertainty.entropy import baseline_confidence, baseline_uncertainty, BASELINE_METHODS
from src.uncertainty.evidence import train_evidence_head, evidence_predict
from src.uncertainty.ensemble import ensemble_decompose
from src.calibration.temperature import fit_temperature, apply_temperature
from src.calibration.metrics import ece, mce, calibration_bins
from src.evaluation.classification import classification_metrics
from src.evaluation.ood import detection_metrics
from src.evaluation.reliability import risk_coverage, uncertainty_by_correctness
from src.visualization import (plot_reliability, plot_uncertainty_hist,
                               plot_risk_coverage, plot_ood_scores,
                               save_predictions, save_metrics, write_report)

SPLITS = ("train", "cal", "test")


def _labels(samples: list[Sample]) -> np.ndarray:
    return np.asarray([s.label for s in samples], dtype=int)


def _predict_split(model, samples, cfg, need_features: bool) -> dict:
    texts = [s.input for s in samples]
    bs = cfg["batch_size"]
    if need_features and hasattr(model, "predict_with_features"):
        return model.predict_with_features(texts, batch_size=bs)
    out = model.predict(texts, batch_size=bs)
    if need_features:
        out["features"] = model.get_features(texts, batch_size=bs)
    return out


def _collect_predictions(cfg, logger, out_dir: Path) -> dict:
    """跑 backbone 得到各 split 的 logits/probs/features，并全部落盘。"""
    need_features = cfg["method"] in ("dirichlet", "ensemble")
    data = load_dataset(cfg["dataset_cfg"], limit=cfg["limit"])
    for sp in ("cal", "test"):
        if not data.get(sp):
            raise ValueError(f"数据集 {cfg['dataset']} 缺少非空 {sp} split")
    model = build_model(cfg, cfg["device_resolved"])

    preds = {"data": data}
    for sp in SPLITS:
        if not data.get(sp):
            continue
        logger.info("预测 %s（%d 条）...", sp, len(data[sp]))
        preds[sp] = _predict_split(model, data[sp], cfg, need_features)
        write_jsonl(out_dir / f"data_{sp}.jsonl", [s.to_dict() for s in data[sp]])
        np.save(out_dir / f"logits_{sp}.npy", preds[sp]["logits"])
        if need_features:
            np.save(out_dir / f"features_{sp}.npy", preds[sp]["features"])

    if cfg.get("ood_dataset"):
        ood = load_dataset(cfg["ood_cfg"], splits=["test"], limit=cfg["limit"])["test"]
        logger.info("预测 OOD %s（%d 条）...", cfg["ood_dataset"], len(ood))
        preds["ood"] = _predict_split(model, ood, cfg, need_features)
        preds["ood_data"] = ood
        write_jsonl(out_dir / "data_ood.jsonl", [s.to_dict() for s in ood])
        np.save(out_dir / "logits_ood.npy", preds["ood"]["logits"])
        if need_features:
            np.save(out_dir / "features_ood.npy", preds["ood"]["features"])
    return preds


def _load_cached(reuse_dir: Path, cfg: dict) -> dict:
    """从历史实验目录复用 logits/features，换方法不重跑 backbone。"""
    preds = {"data": {}}
    for sp in SPLITS:
        f = reuse_dir / f"data_{sp}.jsonl"
        if f.exists():
            preds["data"][sp] = load_samples(f)
            preds[sp] = {"logits": np.load(reuse_dir / f"logits_{sp}.npy")}
            preds[sp]["probs"] = softmax(preds[sp]["logits"])
            preds[sp]["pred"] = preds[sp]["probs"].argmax(axis=1)
            ff = reuse_dir / f"features_{sp}.npy"
            if ff.exists():
                preds[sp]["features"] = np.load(ff)
    if cfg.get("ood_dataset") and (reuse_dir / "data_ood.jsonl").exists():
        preds["ood_data"] = load_samples(reuse_dir / "data_ood.jsonl")
        preds["ood"] = {"logits": np.load(reuse_dir / "logits_ood.npy")}
        preds["ood"]["probs"] = softmax(preds["ood"]["logits"])
        ff = reuse_dir / "features_ood.npy"
        if ff.exists():
            preds["ood"]["features"] = np.load(ff)
    return preds


def _apply_method(cfg, preds: dict, logger, out_dir: Path) -> dict:
    """返回 test 的 probs/confidence/uncertainty/extra，以及 OOD 不确定性。"""
    method = cfg["method"]
    test = preds["test"]
    extra: dict = {}
    notes: list[str] = []
    ood_unc = None

    if method in BASELINE_METHODS:
        probs = test["probs"]
        conf = baseline_confidence(method, test["logits"], probs)
        unc = baseline_uncertainty(method, test["logits"], probs)
        if preds.get("ood"):
            ood_unc = baseline_uncertainty(method, preds["ood"]["logits"])

    elif method == "temperature":
        T = fit_temperature(preds["cal"]["logits"], _labels(preds["data"]["cal"]))
        logger.info("Temperature Scaling：T=%.4f（cal 集拟合）", T)
        probs = apply_temperature(test["logits"], T)
        conf = max_prob(probs)
        unc = 1.0 - conf
        extra["temperature"] = np.full(len(probs), T)
        notes.append(f"温度 T={T:.4f} 在 cal 集拟合；argmax 不变，准确率不变。")
        if preds.get("ood"):
            ood_unc = 1.0 - max_prob(apply_temperature(preds["ood"]["logits"], T))

    elif method in ("dirichlet", "ensemble"):
        if "features" not in test:
            raise ValueError("dirichlet/ensemble 需要特征；当前模型无 get_features，"
                             "或 --reuse-dir 目录缺少 features_*.npy")
        ev = cfg["evidence"]
        K = int(cfg["dataset_cfg"].get("num_classes", 2))
        Xtr, ytr = preds["train"]["features"], _labels(preds["data"]["train"])
        Xcal, ycal = preds["cal"]["features"], _labels(preds["data"]["cal"])
        n_heads = ev["n_heads"] if method == "ensemble" else 1
        heads = []
        for h in range(n_heads):
            seed = cfg["seed"] + 100 * h
            logger.info("训练证据头 %d/%d（seed=%d）...", h + 1, n_heads, seed)
            head, scaler, hist = train_evidence_head(
                Xtr, ytr, Xcal, ycal, K, hidden=ev["hidden_dim"],
                epochs=ev["epochs"], lr=ev["lr"], batch_size=ev["batch_size"],
                kl_anneal_steps=ev["kl_anneal_steps"],
                device=cfg["device_resolved"], seed=seed)
            heads.append((head, scaler))
        # 保存头权重（state_dict）与标准化器
        import torch
        for h, (head, scaler) in enumerate(heads):
            torch.save({"state_dict": head.state_dict(), "scaler": scaler.state(),
                        "in_dim": Xtr.shape[1], "num_classes": K},
                       out_dir / f"evidence_head_{h}.pt")

        outs = [evidence_predict(head, scaler, test["features"],
                                 device=cfg["device_resolved"]) for head, scaler in heads]
        if method == "dirichlet":
            probs = outs[0]["probs"]
            unc = outs[0]["u"]
            extra["u"] = unc
            extra["evidence_total"] = outs[0]["alpha"].sum(axis=1)
            notes.append("Dirichlet：p̂=α/S，u=K/S；u 是参数化相关量，须对照正确率/OOD 检验。")
            if preds.get("ood"):
                ood_out = evidence_predict(heads[0][0], heads[0][1],
                                           preds["ood"]["features"],
                                           device=cfg["device_resolved"])
                ood_unc = ood_out["u"]
        else:
            P = np.stack([o["probs"] for o in outs])
            dec = ensemble_decompose(P)
            probs = dec["probs"]
            unc = dec["epistemic"]
            extra["epistemic"] = dec["epistemic"]
            extra["aleatoric"] = dec["aleatoric"]
            extra["total_entropy"] = dec["total_entropy"]
            notes.append(f"集成 {n_heads} 个证据头：认知不确定性=H(mean)-mean(H)（BALD）。")
            if preds.get("ood"):
                ood_P = np.stack([evidence_predict(head, scaler,
                                                   preds["ood"]["features"],
                                                   device=cfg["device_resolved"])["probs"]
                                  for head, scaler in heads])
                ood_unc = ensemble_decompose(ood_P)["epistemic"]
        conf = max_prob(probs)
    else:
        raise KeyError(f"未知方法：{method}")

    return {"probs": probs, "confidence": conf, "uncertainty": unc,
            "extra": extra, "notes": notes, "ood_uncertainty": ood_unc}


def run_experiment(cfg: dict) -> dict:
    set_seed(cfg["seed"])
    cfg["device_resolved"] = resolve_device(cfg["device"])
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = OUTPUT_DIR / f"{cfg['experiment']}_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(out_dir)
    logger.info("实验 %s ｜ 数据 %s ｜ 模型 %s ｜ 方法 %s ｜ 设备 %s",
                cfg["experiment"], cfg["dataset"], cfg["model"],
                cfg["method"], cfg["device_resolved"])
    (out_dir / "config.json").write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    if cfg.get("reuse_dir"):
        logger.info("复用历史预测：%s", cfg["reuse_dir"])
        preds = _load_cached(Path(cfg["reuse_dir"]), cfg)
    else:
        preds = _collect_predictions(cfg, logger, out_dir)

    res = _apply_method(cfg, preds, logger, out_dir)
    probs, conf, unc = res["probs"], res["confidence"], res["uncertainty"]
    y = _labels(preds["data"]["test"])
    correct = probs.argmax(axis=1) == y

    metrics: dict = {"test": {}}
    metrics["test"].update(classification_metrics(probs, y))
    metrics["test"]["ece"] = ece(probs, y, cfg["ece_bins"])
    metrics["test"]["mce"] = mce(probs, y, cfg["ece_bins"])
    rc = risk_coverage(conf, correct)
    metrics["test"]["aurc"] = rc["aurc"]
    metrics["test"].update(uncertainty_by_correctness(unc, correct))
    metrics["n_test"] = len(y)

    # 基线方法附带温度缩放前后对比（阶段二验收：同批预测多方法统一报告）
    if cfg["calibration"] and cfg["method"] in BASELINE_METHODS and preds.get("cal"):
        T = fit_temperature(preds["cal"]["logits"], _labels(preds["data"]["cal"]))
        p_cal = apply_temperature(preds["test"]["logits"], T)
        metrics["temperature_scaled"] = {"T": T}
        metrics["temperature_scaled"].update(classification_metrics(p_cal, y))
        metrics["temperature_scaled"]["ece"] = ece(p_cal, y, cfg["ece_bins"])

    if res["ood_uncertainty"] is not None:
        metrics["ood"] = {"dataset": cfg["ood_dataset"],
                          "n_ood": len(preds["ood_data"])}
        metrics["ood"].update(detection_metrics(unc, res["ood_uncertainty"]))

    # ---- 落盘 ----
    save_predictions(out_dir, preds["data"]["test"], probs, conf, unc, res["extra"])
    plots = []
    if cfg["plots"]:
        bins = calibration_bins(probs, y, cfg["ece_bins"])
        plots.append(str(plot_reliability(bins, out_dir / "reliability.png",
                                          title=f"{cfg['method']} on {cfg['dataset']}")))
        plots.append(str(plot_uncertainty_hist(unc, correct, out_dir / "uncertainty_hist.png",
                                               xlabel=f"{cfg['method']} uncertainty")))
        plots.append(str(plot_risk_coverage(rc, out_dir / "risk_coverage.png")))
        if res["ood_uncertainty"] is not None:
            plots.append(str(plot_ood_scores(unc, res["ood_uncertainty"],
                                             out_dir / "ood_scores.png")))
    save_metrics(out_dir, metrics)
    write_report(out_dir, cfg, metrics, plots, res["notes"])
    logger.info("完成 ｜ acc=%.4f nll=%.4f ece=%.4f aurc=%.4f → %s",
                metrics["test"]["accuracy"], metrics["test"]["nll"],
                metrics["test"]["ece"], metrics["test"]["aurc"], out_dir)
    for h in list(logger.handlers):  # 释放文件句柄（Windows 下否则目录无法清理）
        if isinstance(h, logging.FileHandler):
            h.close()
            logger.removeHandler(h)
    return {"metrics": metrics, "out_dir": str(out_dir)}