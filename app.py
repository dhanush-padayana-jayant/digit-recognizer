"""Draw a digit in the browser and get the model's prediction.

    python train.py && python app.py      # then open http://127.0.0.1:5000

The canvas is shrunk to the 8x8, 0-16 pixel format of the training data in the browser.
Drawings differ from the scanned digits the model was trained on, so expect lower accuracy
on drawn digits than the test score in the README.
"""
import joblib
import numpy as np
from flask import Flask, jsonify, request

app = Flask(__name__)
_model = None


def model():
    global _model
    if _model is None:
        _model = joblib.load("model.joblib")
    return _model


def validate(payload):
    px = payload.get("pixels") if isinstance(payload, dict) else None
    if not isinstance(px, list) or len(px) != 64:
        raise ValueError("'pixels' must be a list of 64 numbers")
    arr = np.asarray(px, dtype=float)
    if not np.isfinite(arr).all() or arr.min() < 0 or arr.max() > 16:
        raise ValueError("pixel values must be between 0 and 16")
    return arr.reshape(1, -1)


@app.post("/predict")
def predict():
    try:
        x = validate(request.get_json(silent=True))
    except (ValueError, TypeError) as e:
        return jsonify(error=str(e)), 400
    m = model()
    out = {"digit": int(m.predict(x)[0])}
    if hasattr(m, "decision_function"):
        scores = m.decision_function(x)[0]
        e = np.exp(scores - scores.max())
        out["scores"] = (e / e.sum()).round(3).tolist()
    return jsonify(out)


PAGE = """<!doctype html><meta charset=utf-8><title>Digit recognizer</title>
<style>body{font-family:system-ui;text-align:center;margin-top:30px}canvas{border:2px solid #333;
cursor:crosshair;background:#fff}button{font-size:16px;margin:8px;padding:6px 14px}#r{font-size:48px}</style>
<h2>Draw a digit (0-9)</h2><canvas id=c width=240 height=240></canvas><br>
<button id=p>Predict</button><button id=x>Clear</button><div id=r>?</div>
<script>
const c=document.getElementById('c'),g=c.getContext('2d');let d=false;
function clr(){g.fillStyle='#fff';g.fillRect(0,0,240,240);g.fillStyle='#000'}clr();
function pos(e){const r=c.getBoundingClientRect();return[e.clientX-r.left,e.clientY-r.top]}
c.onpointerdown=e=>{d=true;dot(e)};c.onpointerup=()=>d=false;c.onpointermove=e=>{if(d)dot(e)};
function dot(e){const[x,y]=pos(e);g.beginPath();g.arc(x,y,12,0,7);g.fill()}
document.getElementById('x').onclick=()=>{clr();r.textContent='?'};
document.getElementById('p').onclick=async()=>{
 const t=document.createElement('canvas');t.width=t.height=8;const k=t.getContext('2d');
 k.drawImage(c,0,0,8,8);const im=k.getImageData(0,0,8,8).data,px=[];
 for(let i=0;i<64;i++)px.push(Math.round((255-im[i*4])/255*16));
 const res=await fetch('/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({pixels:px})});
 const j=await res.json();document.getElementById('r').textContent=j.digit??j.error};
const r=document.getElementById('r');
</script>"""


@app.get("/")
def index():
    return PAGE


if __name__ == "__main__":
    app.run(debug=False)
