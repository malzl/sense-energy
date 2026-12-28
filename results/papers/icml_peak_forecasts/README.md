# Joint Forecasts of Peaks and Ramps in Electricity Demand

[Read the anonymous draft](main.pdf) or import [the source archive](icml2027_source.zip) into Overleaf. Select main.tex as the root document. The body and appendices are in [main.tex](main.tex) and [supplements.tex](supplements.tex). The source archive includes the references, the ICML 2027 style files and four vector figures.

The draft is written for the Application-driven contribution type. Pages 1–8 contain the paper. The impact statement, AI disclosure and references start on page 9. The proofs start on page 11. The application and transfer checks are in Appendix D.

## Reproduction

[The replication package](reproduction.zip) contains a separate guide, portable scripts and aggregate results. Its figure script regenerates the four PDF files without access to the clinical records. The additional scripts in this working directory use project data and temporary forecast arrays and are outside the Overleaf source package.

The CPU checks used cached public source files and the existing checkpoint. Every public hourly panel reproduced the original ensemble and outcomes. Three fixed mixtures per panel reproduced their scores and paired intervals. The separate ramp models, additional comparators, SENSE and Portugal have aggregate checks only in the package. Model development followed earlier exploratory analysis of some of these dates. The intervals condition on the fitted forecasts.

## Before submission

The authors should check the proof statements, the AI disclosure against their full use of research tools, permission to report the SENSE summaries and the status of any overlapping submissions. The anonymised draft omits personal details and funding acknowledgements. No external submission or repository update is part of this draft.

[ICML 2027 author instructions](https://icml.cc/Conferences/2027/AuthorInstructions) and [contribution types](https://icml.cc/Conferences/2027/ContributionTypes) describe the review requirements.
