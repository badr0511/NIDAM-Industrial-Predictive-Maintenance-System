# NIDAM: predictive maintenance prototype

Detects `Machine failure` on a simulated critical industrial motor using the AI4I 2020 dataset.

## Setup
```bash
pip install -r requirements.txt
# put DATA1.csv in this folder, then:
python train.py                                   # writes model.joblib + metrics.json
python simulator.py --scenario stress --steps 12 --model model.joblib   # inspect rows
streamlit run app.py
```

## Files
- `core.py`: schema, prediction, status thresholds, reference failure-mode rules, recommendations
- `train.py`: Random Forest, balanced class weights, threshold tuned on out-of-fold predictions
- `simulator.py`: normal / stress / manual telemetry in AI4I row format
- `app.py`: Streamlit + Plotly dashboard (tabs: Live telemetry, Record and prediction, Model)

## Adding a jury feature
Add a function in `core.py` (or a new module) that takes the current `row` and `prob`, then render it
in a new `st.tabs` entry in `render()` in `app.py`. The model, simulator and UI are decoupled.
