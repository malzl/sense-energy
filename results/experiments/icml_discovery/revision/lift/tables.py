"""Reproduce the numeric tables in the empirical supplement, from aggregates."""
from transport import PUBLIC
import pandas as pd
from pathlib import Path
p=Path(__file__).parent
import os
os.chdir(p)
trs=['ontario','brazil','sites']
pt=['portugal_original','portugal_additional']
alltasks=PUBLIC+trs+pt
names=dict(zip(alltasks,['GEFCom 2012','GEFCom 2014','GEFCom 2017','ERCOT','ENTSO-E','Great Britain','14 countries','Ontario','Brazil','Clinical sites','Portugal, 64','Portugal, 258']))
def read(t,d='joint_out',tag='scores'):
    return pd.read_csv(p/d/(t+'_'+tag+'.csv'),index_col=0)
def tab(key,title,head,rows):
    print(r'\begin{table}[htbp]\centering\small'+'\n'+r'\caption{'+title+'}'+r'\label{tab:'+key+'}')
    print(r'\setlength{\tabcolsep}{3pt}\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l'+'r'*(len(head)-1)+r'@{}}\toprule')
    print(' & '.join(head)+r'\\ \midrule')
    for row in rows:
        if not row:print(r'\midrule')
        else:
            assert len(row)==len(head)
            print(' & '.join(row)+r'\\')
    print(r'\bottomrule\end{tabular*}\end{table}')
def num(x,n=3):
    return f'{x:.{n}f}'
def dff(x):
    return ('$'+('%.3f'%x)+'$').replace('-0.000','0.000')
def ci(s):
    return '$['+f'{s.low:.3f},{s.high:.3f}'+']$'
print(r"""
\clearpage
\section{Development experiments}\label{app:development}
\subsection{Choice of trajectory forecast}

Table~\ref{tab:smoothing} compares direct trajectory forecasts with forecasts that assign the same hourly marginal predictions to different trajectories. The latter started with 28 Chronos-2 members. In each hour we fixed all readings at or above the required capacity of their original trajectory and reassigned lower readings in descending order. Each reading went to the eligible trajectory with highest preference for that reading. An eligible trajectory had an unassigned value in that hour and a capacity above the reading. This preserves $m$, $D$ and the hourly distributions. The score for the ramp can change.

A smoothing pass used the sum of neighbouring readings as the preference, with an additional weight of 12, 3 or 0 on the original reading. We updated odd hours before even hours. The nine candidates comprised the original trajectories, three single passes, a second pass with zero additional weight and four alternative preferences. These were independent standard normal values, the original trajectory peak, the original reading plus Gaussian noise with half its hourly ensemble standard deviation, and the original reading plus 1.5 times the trajectory peak. We fitted nonnegative weights that sum to one to minimise the average of the scores for mean demand and ramp, each divided by its original mean score in the earlier sample.

We repeated the comparison directly on PathFM trajectories in four groups of 28. We scored all 112 members together. The eight candidates were the original forecast, one, two, four or eight smoothing passes with zero additional weight, and the three alternatives based on the peak, independent noise or a perturbed reading. We fitted a mixture to ramp CRPS alone. In this experiment a fitted mixture beat the unmodified PathFM forecast on only three panels. Both comparisons were available during development. Their scores describe the choice of reference forecast.
""")
rows=[]
for t in PUBLIC:
    z=read(t,'../controls/panels','coverage')
    v=z[z.target=='ramp'].set_index('method')
    n=read(t,'../native/revised','metrics')
    assert abs(n.loc['initial','ramp']-read(t).loc['native','ramp'])<1e-8
    rows.append([names[t]]+[num(v.loc[k,'crps']) for k in ['climate28','direct_forest','history','budget']]+[num(n.loc[k,'ramp']) for k in ['initial','twice','eight','constrained']])
tab('smoothing',r'Ramp CRPS on the seven development panels. History assigns Chronos-2 quantiles by past errors. Fit 1 revises this forecast. The last three columns revise PathFM using two or eight smoothing passes, or the fitted mixture (Fit 2).',['Panel','28 weeks','Forest','History','Fit 1','PathFM','Two','Eight','Fit 2'],rows)
rows=[]
for t in alltasks:
    a=read(t)
    if t in ['ontario','sites']:rows.append([])
    rows.append([names[t]]+[num(a.loc[k,j]) for j in ['limit','ramp','hour'] for k in ['native','joint']]+[num(a.loc['joint','infeasible'],3)])
tab('all',r'CRPS before and after the joint revision. Each pair of columns gives PathFM first and the joint revision second. The last column gives the percentage of ensemble members for which the attained ramp differs from the scalar target by more than $10^{-8}$ normalised units. The two Portuguese groups use the same calibration maps.',['Panel','Capacity','Revised','Ramp','Revised','Hourly','Revised',r'Clipped (\%)'],rows)
print(r"""
The joint revision also changes the hourly distributions. Table~\ref{tab:all} reports all three scores on every panel. In Great Britain the upper tail of the ramp forecast became less accurate. The frequency above the 90th percentile rose from 7.7\% to 17.6\%. In contrast, the capacity exceedance rate fell from 20.4\% to 10.9\%. The two calibration maps can therefore have different uses even within one panel.

\clearpage
\section{Calibration, uncertainty and numerical checks}\label{app:checks}
\subsection{Quantiles and import limits}

Table~\ref{tab:cover} shows empirical exceedance frequencies for the original and revised forecasts. We use the smallest forecast value whose cumulative probability reaches the nominal level. The event is a strict exceedance. Discreteness of the predictive distribution and ties can affect the attainable rates. An average close to nominal need not imply calibration conditional on a specific site, region or week. Table~\ref{tab:ctl} reports the corresponding cost and reliability measures. The proposed limit is chosen before the week begins. The controller responds to observed demand in each hour and uses only the remaining energy.
""")
rows=[]
for t in trs+pt:
    if rows:rows.append([])
    a=read(t)
    for h,key in enumerate(['limit','ramp','peak']):
        rows.append([names[t] if not h else '', ['Capacity','Ramp','Peak'][h]]+[num(a.loc[k,key+'_above'+str(u)],1) for u in [50,80,90,95] for k in ['native','joint']])
tab('cover',r'Percentage of observations above four forecast percentiles. Each pair of columns compares PathFM with the joint revision (Rev.). Nominal frequencies are 50, 20, 10 and 5\%, respectively. Peak denotes maximum demand before discharge.',['Panel','Target','50th','Rev.','80th','Rev.','90th','Rev.','95th','Rev.'],rows)
rows=[]
for t in trs:
    if rows:rows.append([])
    directory='apply' if t=='sites' else 'transfer'
    a=read(t,directory)
    b=read(t,directory,'paired')
    b=b.loc[(b.index=='local')&(b.reference=='native')].set_index('measure')
    for j,key in enumerate(['booked','limit_above90','overrun','limit_loss90']):
        v=b.loc[key]
        rows.append([names[t] if not j else '', ['Mean limit','Failure rate','Mean overrun','Quantile loss'][j]]+[num(a.loc[k,key]) for k in ['native','local']]+[dff(v['mean']),ci(v)])
tab('ctl',r'Consequences of setting the import limit at the 90th percentile. Failure rates are percentages. Other quantities use points of recent mean demand. The last two columns report the capacity revision minus PathFM and the paired interval.',['Panel','Quantity','PathFM','Revised','Difference',r'95\% interval'],rows)
print(r"""
\subsection{Comparison of trajectory corrections}

Table~\ref{tab:method} separates changes to hourly readings from recalibration of the scalar forecasts. All capacity corrections agree on the distribution of required capacity on these three panels. A change to the path can therefore be assessed without a change in its capacity score. Resampling pairs members by the ordering of original capacity. For comparison with the joint revision we also report the affine correction, which uses both recalibrated targets. The mean absolute change averages the absolute difference from the original hourly forecast across members and hours before aggregation across cases.
""")
rows=[]
for t in trs:
    if rows:rows.append([])
    base=read(t,'apply' if t=='sites' else 'transfer')
    for h,(k,label) in enumerate([('native','PathFM'),('resample','Resample members'),('uniform','Uniform shift'),('scale','Rescale'),('peak_only','Change high values'),('local','Capacity revision'),('affine','Affine correction'),('joint','Joint revision')]):
        a=(read(t) if h>=6 else base).loc[k]
        rows.append([names[t] if not h else '',label]+[num(a[key]) for key in ['limit','ramp','hour','distance']]+[num(a['edited'],1)])
tab('method',r'Forecast scores and changes to readings. The first three numeric columns are CRPS. Change denotes the mean absolute change in points of recent demand. Edited is the percentage of hourly predictions that change by more than numerical tolerance ($10^{-9}$ for capacity comparisons and $10^{-8}$ for joint comparisons).',['Panel','Method','Capacity','Ramp','Hourly','Change',r'Edited (\%)'],rows)
print(r"""
To check whether the adjustment transfers to a smaller battery, we reduced power and energy together, without refitting. Table~\ref{tab:device} shows the change in CRPS relative to PathFM for the corresponding device. The schedule set for each smaller device is a subset of the original set, so Corollary~\ref{cor:smaller} applies. At zero power and energy, the required capacity equals the original demand peak before discharge.
""")
rows=[]
for t in trs:
    a=read(t,'apply' if t=='sites' else 'transfer','paired')
    a=a[(a.index=='local')&(a.reference=='native')].set_index('measure')
    rows.append([names[t]]+[dff(a.loc[k,'mean']) for k in ['peak','battery25','battery50','battery75','limit']])
tab('device',r'Difference in required capacity CRPS for smaller devices, capacity revision minus PathFM. Percentages denote fractions of the original power and energy limits. Only the last device was used to fit the calibration map.',['Panel','No battery',r'25\%',r'50\%',r'75\%',r'100\%'],rows)
print(r"""
\clearpage
\subsection{The number of trajectories}

We tested the sensitivity to ensemble size with one random permutation of the 112 members per forecast. We used the first 14, 28, 56 or all members without replacement, restored their original order and re-estimated the calibration maps at each size. Table~\ref{tab:sizes} compares the joint revision with whole-trajectory reweighting on the same members. The effective number of members is $1/\sum_i w_i^2$ for fitted probabilities $w_i$. The intervals condition on the random subsets. The 112-member comparison reproduced the full analysis for each panel.
""")
rows=[]
for t in trs:
    if rows:rows.append([])
    a=read(t,'sizes_out','paired')
    b=read(t,'sizes_out','fit').set_index('members')
    for j,n in enumerate([14,28,56,112]):
        c=a[a.members==n].set_index('measure')
        rows.append([names[t] if j==0 else '',str(n),num(b.loc[n,'ess'],1),num(b.loc[n,'fit'],4),num(b.loc[n,'joint'],4)]+[dff(c.loc[k,'joint_minus_reweight']) for k in ['limit','ramp','hour']])
tab('sizes',r'Comparison with whole-trajectory reweighting. The first four numeric columns give ensemble size, effective size after reweighting, and squared CDF distances to the two target distributions summed and multiplied by 100 for each method. The final three columns give differences in CRPS on observations, joint revision minus reweighting.',['Panel','Size','Effective','Reweighted','Joint','Capacity','Ramp','Hourly'],rows)
print(r"""
A small proportion of incompatible ramp targets need not imply a small distance to the desired CDFs. At clinical sites with 112 members, only 0.27\% of ramp targets changed. Reweighting nevertheless achieved a smaller distance to the proposed CDFs than the joint revision. This discrepancy measures agreement with the separately calibrated forecasts, not accuracy against observations. At 14 members the hourly score difference between the joint revision and reweighting was $-0.198$ points ($[-0.326,-0.055]$) at clinical sites. At 112 members it was $-0.075$ ($[-0.197,0.060]$).

\subsection{Calendar blocks and recurring sites}

For a paired score difference $z_{st}$ at series $s$ and week $t$, draw one independent exponential weight of mean one for each calendar block and one for each series cluster. Denote the weights assigned to week $t$ and series $s$ by $v_t$ and $w_s$. For observed weeks $\mathcal T_s$ the replicate is
\[
  \frac{1}{\sum_s w_s}\sum_s w_s
  \frac{\sum_{t\in\mathcal T_s}v_t z_{st}}{\sum_{t\in\mathcal T_s}v_t}.
\]
All regions in a given panel share the calendar weights. All sites in a trust share the cluster weight. For other panels we draw one cluster weight per series. We use the empirical 2.5th and 97.5th percentiles over 3,999 paired draws. The intervals are pointwise. With only four Brazilian subsystems, uncertainty about performance in other systems is especially difficult to estimate.
""")
rows=[]
for t in trs:
    a=read(t,'comparisons','checks').reset_index()
    a=a[a.ref=='native']
    for j,key in enumerate(['limit','ramp']):
        z=a[a.measure==key].set_index('weeks')
        rows.append([names[t] if j==0 else '', ['Capacity','Ramp'][j],dff(z.loc[2,'diff'])]+[ci(z.loc[n]) for n in [2,4,8]])
tab('block',r'Sensitivity to calendar dependence. The score difference is joint revision minus PathFM. Each interval uses the same series clusters and the indicated length of contiguous calendar blocks.',['Panel','Target','Difference','Two weeks','Four weeks','Eight weeks'],rows)
print(r"""
Table~\ref{tab:block} compares three block lengths. The interval for capacity in Brazil and that for ramp at clinical sites remain below zero. When the test trust is excluded from calibration, ramp CRPS at the clinical sites changes from 15.15 to 14.33 ($-0.83$, $[-1.86,-0.09]$) and hourly CRPS changes by $-0.001$ ($[-0.015,0.011]$).

\subsection{A second source of trajectories}

To assess how the input trajectories affect the results, we repeated the joint revision with the 28 Chronos-2 members. Table~\ref{tab:second} shows why the initial comparison matters. Where the original ensemble overstates ramps, recalibration can give larger reductions in CRPS than it gives for PathFM. At the clinical sites it increases capacity CRPS for the Chronos-2 ensemble. This comparison varies both the model and the way in which trajectories are obtained.
""")
rows=[]
for t in trs:
    a=read(t,'second')
    rows.append([names[t]]+[num(a.loc[k,j]) for j in ['limit','ramp','hour'] for k in ['native','joint']])
tab('second',r'Joint correction of Chronos-2 quantiles combined with ranks of earlier errors. Each pair of columns gives CRPS before and after the joint revision on the same observations.',['Panel','Capacity','Revised','Ramp','Revised','Hourly','Revised'],rows)
print(r"""
\subsection{Independent numerical checks}

We enumerated 2,401 integer trajectories with four readings, power limit 2 and energy limit 4. All 50 feasible integer schedules gave the reductions in Theorem~\ref{thm:gains}. The observed sets of attainable integer capacities agreed with Theorem~\ref{thm:joint} on the tested grid. The fixed endpoint construction passed 12,770 comparisons of feasibility and pointwise distance. For Theorem~\ref{thm:exact}, we compared the minimum distance with a separate linear program for each directed adjacent pair. The 4,048 programs covered 438 specifications with two to nine observations, including infeasible values. The maximum difference between the analytic and numerical optima for feasible cases was below $10^{-12}$. These finite checks complement the proofs.
""")
print(r"""
\clearpage
\section{Peak reductions from a schedule chosen in advance}\label{app:schedules}

The controller in Section~\ref{sec:experiments} reacts to current demand. Here we consider a separate decision that must be taken before the week begins. We choose a single block of two hours at 20\% or four hours at 10\% of recent mean demand. These alternatives require the same energy. We allow all 167 and 165 respective starting times for which the block fits in the week. We maximise the forecast mean reduction in peak demand, with ties within $10^{-12}$ resolved first by shorter duration and then by earlier start.

The fixed schedule maximises average realised reduction in the estimation period for each series. One clinical site without an earlier outcome uses the pooled choice. The hindsight comparison takes the best of the same 332 blocks on the observed week. We calculate realised reductions by direct subtraction from observed demand. Table~\ref{tab:schedules} reports the average reduction and the percentage of schedule choices that differ from PathFM. All forecast comparisons use identical observations.
""")
rows=[]
for t in trs:
    if rows:rows.append([])
    a=read(t,'decisions_out','decisions').set_index('method')
    b=read(t,'decisions_out','paired')
    b=b[b.reference=='native'].set_index('method')
    for j,(k,label) in enumerate([('fixed','Fixed by series'),('native','PathFM'),('joint','Joint revision'),('affine','Affine correction'),('resample','Resample members'),('reweight','Reweight members'),('oracle','Hindsight')]):
        r=a.loc[k]
        row=[names[t] if not j else '',label,num(r.gain)]
        if k in ['fixed','oracle','native']:row+=['--']*4
        else:
            c=b.loc[k]
            row+=[num(c.changed_pct,1),num(c.absolute_diff),dff(c.gain_diff),'$['+num(c.gain_diff_low)+','+num(c.gain_diff_high)+']$']
        rows.append(row)
tab('schedules',r'Simulated reductions in points of recent mean demand. Switches are the percentage of forecasts with a different schedule from PathFM. Absolute change is the mean absolute difference in realised reduction. The last two columns give the signed mean difference from PathFM and its paired interval.',['Panel','Schedule','Reduction',r'Switches (\%)','Abs. change','Difference',r'95\% interval'],rows)
print(r"""
We verified equality of every block reduction before and after the joint revision for each member of each of the 6,264 forecasts. The largest absolute discrepancy was below $10^{-12}$ in normalised units. This verifies the implementation of Theorem~\ref{thm:gains}. The measured effects of alternative choices are smaller than the difference from the best block in hindsight. In particular, changing the choice in a given week can increase or decrease the realised reduction. The absolute and signed changes in Table~\ref{tab:schedules} distinguish these two effects.

\section{Data and code availability}

The accompanying archive contains the analysis code, the protocol for the two geographic comparisons, instructions to obtain public data, numerical checks, aggregate tables and code to reproduce the figures. The development panels use \href{https://huggingface.co/datasets/autogluon/fev_datasets/tree/d3e7e720f4158eab03ebcb021f1cce779cd92acc}{archived fev-bench data}, \href{https://www.neso.energy/data-portal/historic-demand-data}{NESO open data} and the \href{https://github.com/hkuedl/Heat-Cold_Wave_Load_Forecasting/tree/0036608424c12597a4dbebf564842593831d0b54}{European archive}. Ontario inputs are available from the \href{https://reports-public.ieso.ca/public/DemandZonal/}{Independent Electricity System Operator}. Brazilian inputs are hourly subsystem loads from the \href{https://dados.ons.org.br/dataset/curva-carga}{Operador Nacional do Sistema El\'etrico} (CC BY), combined across annual files, divided into weeks and normalised by preceding mean demand. The Portuguese inputs come from the \href{https://doi.org/10.24432/C58C86}{UCI electricity archive}. The models are \href{https://huggingface.co/autogluon/pathfm-125m}{PathFM-125M} and \href{https://huggingface.co/amazon/chronos-2/tree/29ec3766d36d6f73f0696f85560a422f50e8498c}{Chronos-2}. The SENSE observations require authorised access \citep{sense,sdruk}. Only aggregate empirical results for clinical sites are distributed.
""")
