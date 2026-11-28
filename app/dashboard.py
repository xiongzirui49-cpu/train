# -*- coding: utf-8 -*-
"""可选只读看板：浏览 outputs 下各实验的指标、报告与图表。

运行（需 pip install streamlit）：
  streamlit run app/dashboard.py
组员无需理解底层代码即可复现/查看实验。写入实验仍走 run.py。
"""
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"

st.set_page_config(page_title="UQ-Lab", layout="wide")
st.title("UQ-Lab · 实验看板")

exps = sorted([p for p in OUT.glob("*") if p.is_dir() and (p / "metrics.json").exists()],
              key=lambda p: p.stat().st_mtime, reverse=True)
if not exps:
    st.info("暂无实验。先用 run.py 跑一个，例如：python run.py --model mock --method softmax --experiment smoke")
    st.stop()

sel = st.selectbox("选择实验", exps, format_func=lambda p: p.name)
import json
m = json.loads((sel / "metrics.json").read_text(encoding="utf-8"))

col1, col2 = st.columns(2)
with col1:
    st.subheader("指标")
    st.json(m)
with col2:
    st.subheader("图表")
    for png in ("reliability.png", "uncertainty_hist.png", "risk_coverage.png", "ood_scores.png"):
        if (sel / png).exists():
            st.image(str(sel / png), caption=png)

st.subheader("报告")
st.markdown((sel / "report.md").read_text(encoding="utf-8"))