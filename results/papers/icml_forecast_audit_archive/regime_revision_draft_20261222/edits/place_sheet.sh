#!/bin/bash
# the check sheet for the audit goes beside the paper
S=/tmp/claude-1018/s/533246995823/scratchpad; P=/home/malzn/sense-energy/results/papers/icml_forecast_audit
mkdir -p $P/audit_check && cp $S/sheet/out/audit_check.pdf $S/sheet/out/audit_check.csv $P/audit_check/ && ls -la $P/audit_check | tail -2
