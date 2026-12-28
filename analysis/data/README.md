# External-capability data for the capability-gap figure
`external_benchmarks.csv`: scores copied from the technical reports named in the
`source` column (PDFs read directly; no aggregator sites). External axis = mean
of MMMU, MathVista(mini), MathVision. VisuoSelf values come from
`analysis/experiment_summary.json`. Only models with all three scores in the
official reports are included (n=8); GPT-4o, Intern-S1-Pro, GPT-5.6-Sol, Claude models and
GLM-5V-Turbo were excluded because no comparable official numbers were retrieved
(Intern-S1-Pro reports MMMU-Pro only; GLM-5V-Turbo reports coding/agent benchmarks).
GPT-4o was dropped: its only available numbers (GPT-4o-0513, Qwen2.5-VL report) are
third-party values for a different snapshot than the one evaluated.
Caveat: reports use their own evaluation settings, so the axis is indicative.
