"""Generate a local, self-contained view of the aggregate comparisons."""

import argparse
import json
from pathlib import Path

import pandas as pd

MODELS = {
    "bolt_tiny": "Chronos-Bolt Tiny",
    "bolt_mini": "Chronos-Bolt Mini",
    "c2": "Chronos-2",
    "c2_lora": "Chronos-2 (LoRA)",
    "ttm": "TinyTimeMixer R2",
    "linear": "Linear",
    "patch": "PatchTST variant",
}
SCHEDULES = {
    "early": ["16:30 only", "The loss covers the 48 half hours of the next day, at leads 16–63."],
    "sampled": [
        "Sampled origins",
        "Each pass draws a new origin uniformly from the 337 possible positions in each record. The loss covers the next 63 half hours. The target day can be absent or only partly present.",
    ],
    "all_leads": [
        "16:30, all 63 leads",
        "The loss covers all 63 half hours from 16:30 to the end of the next day.",
    ],
    "late": ["Midnight only", "The loss covers the next day at leads 1–48."],
    "mix10": [
        "10% at 16:30",
        "Each date keeps the same forecast origin in every pass. The other forecasts use midnight.",
    ],
    "mix30": [
        "30% at 16:30",
        "Each date keeps the same forecast origin in every pass. The other forecasts use midnight.",
    ],
    "balanced": [
        "50% at 16:30",
        "One date per pair is assigned to each forecast origin. Assignments stay fixed across passes.",
    ],
    "mix70": [
        "70% at 16:30",
        "Each date keeps the same forecast origin in every pass. The other forecasts use midnight.",
    ],
    "mix90": [
        "90% at 16:30",
        "Each date keeps the same forecast origin in every pass. The other forecasts use midnight.",
    ],
    "varied": [
        "Varied origins",
        "In each pass the earlier 70% receive a new origin from 16:30 to 20:00. The other 30% receive an origin from 20:30 to midnight. Every input starts at the same time within the record.",
    ],
}

DOC = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Evaluating the midnight forecast</title>
<style>
*{box-sizing:border-box}body{font-family:Arial,sans-serif;background:#f7f8fa;color:#192838;max-width:1180px;margin:0 auto;padding:24px;font-size:15px;line-height:1.55}
h1,h2{font-family:Georgia,serif;font-weight:normal;line-height:1.16;letter-spacing:-.02em}h1{font-size:clamp(28px,4vw,44px);margin:14px 0}
h2{font-size:26px;margin:1.2em 0 .45em}p{margin:.65em 0;max-width:91ch}
.controls{display:flex;flex-wrap:wrap;gap:14px 24px;margin-top:1.25em}
label{font-weight:bold;font-size:13px;letter-spacing:.02em;display:inline-block}select{font-size:15px;display:block;margin:4px 0 0;background:white;min-width:175px;border:1px solid #9aabba;border-radius:4px;padding:8px 26px 8px 9px;color:#192838}
.scroll{overflow:auto;background:white;border:1px solid #d5dfe6;margin:13px 0}
table{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}th{font-weight:600}th,td{text-align:right;border-bottom:1px solid #dde4ea;padding:10px 12px;white-space:nowrap;line-height:1.4}th:first-child,td:first-child{text-align:left}
thead{background:#e8eef3}tbody tr:last-child>*{border-bottom:0}td small,th small{display:block;color:#546473;font-size:12px;font-weight:400}
.neg{color:#943300}.pos{color:#00634c}tr.sel>th{border-left:4px solid #14758b;padding-left:8px}article{border-top:1px solid #aebcc7;margin-top:30px}
#overview button{font:inherit;background:transparent;text-align:left;cursor:pointer;border:none;padding:0;color:#155a76;text-decoration:underline;text-underline-offset:3px}
#detail td{padding:0}#detail button{border:2px solid transparent;width:100%;padding:11px 20px;cursor:pointer;font:inherit;line-height:1.4;color:#142635;font-variant-numeric:tabular-nums}
#detail button[aria-pressed=true]{border:2px solid #111b26}button:focus-visible,select:focus-visible{outline:2px solid #005a7a;outline-offset:-3px}
#readout{border-left:3px solid #226577;padding:3px 14px;font-size:15px}#readout strong{font-variant-numeric:tabular-nums}
.hint{color:#465a6a;font-size:14px}#totals{font-weight:bold;font-size:13px;letter-spacing:.02em;color:#35687a}
@media(max-width:700px){body{padding:13px}th,td{padding:8px}}
</style>
<main><div id="totals"></div><h1>Evaluating the midnight forecast</h1>
<p class="hint">These comparisons use matched training budgets and a separate fivefold split. The four repetitions in the main study use a different optimiser schedule and are reported separately in the paper.</p>
<p>Both forecasts cover the same day. At midnight the model has 15 more half-hourly readings than it had at 16:30. A <strong class="pos">positive reduction in CRPS</strong> favours the update. A <strong class="neg">negative reduction</strong> favours the original forecast.</p>
<div class="controls"><label>Electricity data<select id="src"><option value="sense">SENSE, England</option><option value="uci">Portugal</option></select></label>
<label>Training for the comparison<select id="sched"></select></label>
<label>Learning rate<select id="decay"><option value="flat">Constant</option><option value="linear">Linear decay</option></select></label></div>
<p class="hint" id="plan"></p>
<h2>Which forecast was more accurate?</h2>
<p id="n"></p>
<div class="scroll"><table id="overview"><thead><tr><th>Model</th><th>In-sample<small>Reduction (%)</small></th><th>Same dates held out<small>Reduction (%)</small></th><th>Later dates<small>Reduction (%)</small></th><th>In-sample gap<small>Percentage points</small></th></tr></thead><tbody></tbody></table></div>
<p class="hint">Each entry uses the learning rate and the number of passes that minimised validation CRPS across both forecast origins in each fold. The 95% intervals reflect variation across trusts or customers and 14-day periods, conditional on the fitted models. Each forecast uses a distribution over nine ordered deciles except TinyTimeMixer, for which CRPS of a point mass equals absolute error.</p>
<article><h2>What did training for midnight add?</h2>
<p>On the later dates we compared two midnight forecasts with the same original 16:30 forecast. The first uses the existing model. The second uses a separately fitted model trained for midnight. The middle column gives the difference in percentage points.</p>
<p class="hint" id="policy-label"></p>
<div class="scroll"><table id="policy"><thead><tr><th>Model</th><th>Update only<small>Reduction (%)</small></th><th>Additional gain from retraining<small>Percentage points</small></th><th>Update and retrain<small>Reduction (%)</small></th></tr></thead><tbody></tbody></table></div>
<p class="hint">These comparisons always start with the 16:30 model. They change with the dataset and learning rate profile. The intervals use common weights for all three forecasts. A large gain from retraining can arise when a model has never learnt to predict the first 15 leads.</p></article>
<article><h2>What happens when the dates are divided between two origins?</h2>
<p>Each target entered the loss once per pass. We used one common rate and number of passes per fold for both schedules. The comparison below changes with the dataset and learning rate profile above. With equal shares, the pooled gap is close to zero because two gaps of opposite sign cancel. Dates assigned to 16:30 keep a positive gap and dates assigned to midnight a negative one in all 28 comparisons (Figure 5 of the paper and tables/exposure_halves.csv).</p>
<div class="controls"><label>Training schedules<select id="arms"><option value="early">16:30 only and equal shares</option><option value="mix70">Fixed and varied origins at 70% early</option></select></label></div>
<p class="hint" id="matchnote"></p>
<div class="scroll"><table id="match"><thead><tr><th>Model</th><th>Original gap<small>Points</small></th><th>Alternative gap<small>Points</small></th><th>Original optimism<small>Scaled CRPS</small></th><th>Alternative optimism<small>Scaled CRPS</small></th></tr></thead><tbody></tbody></table></div>
<p class="hint">The in-sample gap is the benefit of updating on held-out dates minus the benefit on training dates. Optimism is the held-out CRPS minus the CRPS on the same dates in training, averaged over both origins. Both columns report signed estimates and conditional 95% intervals.</p></article>
<article><h2>How much did the results depend on the fit?</h2>
<div class="controls"><label>Model<select id="model"></select></label><label>Quantity<select id="stat">
<option value="gap">In-sample gap (points)</option><option value="train">In-sample (%)</option><option value="held">Same dates held out (%)</option><option value="validation">Validation CRPS</option>
</select></label></div>
<p id="settings" class="hint"></p>
<div class="scroll"><table id="detail"><thead><tr><th>Initial rate</th><th>1 pass</th><th>2 passes</th><th>4 passes</th><th>8 passes</th><th>16 passes</th></tr></thead><tbody></tbody></table></div>
<p id="readout" aria-live="polite"></p>
<p class="hint">Select a cell for the estimates and intervals. A positive gap means that the in-sample backtest makes the update look worse than it is. The later period was evaluated only at the checkpoint chosen in each fold. Lower validation CRPS indicates greater accuracy. The two learning rate schedules share the same initial rates. With linear decay the rate decreases toward zero over 16 passes.</p></article>
<article><h2>How to read the comparison</h2>
<p>Each fold uses three groups of records for training, one for validation and one for the comparison on the same dates held out. We rotated the five groups, kept the two dates of each pair together and averaged losses per target before we calculated percentages. For pretrained models, selection also allowed the initial weights.</p>
<p>When a model trains exclusively on the 48 target readings at 16:30, the first 15 output positions receive no direct supervision. The midnight update uses those positions. Compare 16:30 with all 63 leads to see how this difference affects accuracy, especially for models trained from scratch.</p>
<p class="hint">The settings reuse the same records. The comparisons are descriptive and share sources of uncertainty. The results here use batches of 128 and a fixed number of passes. The separate experiment with the AutoGluon sampler uses a different budget and batches of 32.</p></article></main>
<script>
const data=__DATA__;
const $=id=>document.getElementById(id);
let focusKey='0.00001:4';
function choices(id,labels){for(const [v,k] of Object.entries(labels)){$(id).add(new Option(typeof k==='string'?k:k[0],v))}}
choices('sched',data.plans);choices('model',data.names);
const fmt=x=>x==null?'—':Number(x).toFixed(2).replace('-','−');
const range=(r,k)=>'['+fmt(r[k+'_lo'])+', '+fmt(r[k+'_hi'])+']';
const rate=v=>v===0?'initial weights':Number(v).toExponential(0).replace('e-',' × 10⁻').replace(/[1-6]$/,v=>'⁰¹²³⁴⁵⁶'[Number(v)]);
const matches=r=>r.src===$('src').value&&r.schedule===$('sched').value&&r.decay===$('decay').value;
const active=r=>matches(r)&&r.model===$('model').value;
function render(){
 const s=data.selected.filter(matches),model=$('model').value;
 $('plan').textContent=data.plans[$('sched').value][1];
 $('n').textContent=$('src').value==='sense'?'We compared 1,986 earlier site-days with 19,950 later site-days across 77 clinical sites.':'We compared 2,400 earlier customer-days with 27,760 later customer-days across 80 customers.';
 $('overview').tBodies[0].innerHTML=s.map(r=>'<tr class="'+(r.model===model?'sel':'')+'"><th><button data-model="'+r.model+'">'+data.names[r.model]+'</button></th>'+['train','held','later','gap'].map(k=>'<td class="'+(k==='gap'?'':r[k]>0?'pos':'neg')+'">'+fmt(r[k])+'<small>'+range(r,k)+'</small></td>').join('')+'</tr>').join('');
 const policy=data.policy.filter(r=>r.src===$('src').value&&r.decay===$('decay').value);
 $('policy-label').textContent=$('src').selectedOptions[0].text+' · '+$('decay').selectedOptions[0].text+' learning rate profile';
 $('policy').tBodies[0].innerHTML=policy.map(r=>'<tr class="'+(r.model===model?'sel':'')+'"><th>'+data.names[r.model]+'</th>'+['same','extra','combined'].map(k=>'<td class="'+(r[k]>0?'pos':'neg')+'">'+fmt(r[k])+'<small>'+range(r,k)+'</small></td>').join('')+'</tr>').join('');
 const pair=$('arms').value;
 const mx=data.exposure.filter(r=>r.src===$('src').value&&r.decay===$('decay').value&&r.first===pair);
 $('matchnote').textContent=$('src').selectedOptions[0].text+' · '+$('decay').selectedOptions[0].text+' learning rate profile. '+(pair==='early'?'The alternative assigns one date in each pair to 16:30 and the other to midnight.':'The alternative retains the early and late groups but draws a new half hour within each group in every pass.');
 $('match').tBodies[0].innerHTML=mx.map(r=>'<tr class="'+(r.model===model?'sel':'')+'"><th>'+data.names[r.model]+'</th>'+['gap_first','gap_second','gain_first','gain_second'].map(k=>'<td>'+fmt(r[k])+'<small>'+range(r,k)+'</small></td>').join('')+'</tr>').join('');
 const v=data.folds.filter(active);
 $('settings').textContent='Selections in folds 1–5, as initial rate and number of passes. '+v.map(r=>r.epoch?rate(r.rate)+' after '+r.epoch:'initial weights').join(', ')+'.';
 const tab=data.fixed.filter(active),k=$('stat').value;
 let d=tab.find(r=>r.rate+':'+r.epoch===focusKey) || tab.find(r=>r.epoch>0);
 const max=k==='validation'?Math.max(...tab.map(r=>r[k]||0)):15;
 $('detail').tBodies[0].innerHTML=[1e-6,1e-5,1e-4,1e-3].map(a=>'<tr><th>'+rate(a)+'</th>'+[1,2,4,8,16].map(e=>{
 let r=tab.find(x=>x.rate===a&&x.epoch===e);
 if(!r||r.folds<5)return '<td>—</td>';
 let key=a+':'+e,color=k==='validation'?'92,127,158':r[k]>0?'24,141,127':'222,111,40',alpha=Math.min(.40,.4*Math.abs(r[k])/max);
 return '<td><button data-key="'+key+'" aria-pressed="'+(r===d)+'" style="background:rgba('+color+','+alpha+')">'+fmt(r[k])+'</button></td>'}).join('')+'</tr>').join('');
 $('readout').innerHTML=d&&d.folds===5?'<strong>'+data.names[model]+' · '+rate(d.rate)+' · passes: '+d.epoch+'</strong><br>In-sample benefit '+fmt(d.train)+'% '+range(d,'train')+' and on the same dates held out '+fmt(d.held)+'% '+range(d,'held')+'. The in-sample gap was '+fmt(d.gap)+' points '+range(d,'gap')+'. Mean validation CRPS was '+fmt(d.validation)+'.':'No complete estimate.';
}
$('totals').textContent=data.fixed.filter(r=>r.epoch>0).length.toLocaleString('en-GB')+' comparisons · '+data.selected.length+' sets of validation results';
for(const e of document.querySelectorAll('select'))e.onchange=render;
$('overview').onclick=e=>{if(e.target.dataset.model){$('model').value=e.target.dataset.model;render()}};
$('detail').onclick=e=>{if(e.target.dataset.key){focusKey=e.target.dataset.key;render();$('detail').querySelector('[aria-pressed=true]').focus({preventScroll:true})}};
render();
</script></html>"""


def render(base):
    data = {"names": MODELS, "plans": SCHEDULES}
    for key in ["fixed", "selected", "folds", "policy"]:
        df = pd.read_csv(base / f"grid_{key}.csv")
        data[key] = json.loads(df.to_json(orient="records", double_precision=9))
    data["exposure"] = json.loads(pd.read_csv(base / "exposure.csv").to_json(orient="records",double_precision=9))
    return DOC.replace("__DATA__", json.dumps(data, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", type=Path, default=Path(__file__).parent / "tables")
    ap.add_argument("--output", type=Path, default=Path("forecast_updates.html"))
    args = ap.parse_args()
    args.output.write_text(render(args.tables), encoding="utf-8")
