# Writing and figure best practices for an ML conference paper

Notes compiled 2026-12-22 from primary sources, for revising an eight-page two-column ICML paper
after feedback that the text and figures read as machine-written, lack structure and lack a
motivating narrative. The notes cover sources only. They say nothing about any particular paper.

Verification key used below:

- **[verbatim]**: I read the source text myself (PDF text extraction or raw wikitext) and the quote is
  copied from it.
- **[fetched]**: the page was read through a web-fetch tool that returns a summary. Quotes are as
  the tool returned them. They are probably accurate but I did not check them character by character.
- **[not verified]**: I could not reach the source or the claim is my own inference.

## Sources

| Tag | Source | URL | Status |
|---|---|---|---|
| NANDA | Neel Nanda, "Highly Opinionated Advice on How to Write ML Papers" (Alignment Forum, 2025) | https://www.alignmentforum.org/posts/eJGptPbbFPZGLpjsp/highly-opinionated-advice-on-how-to-write-ml-papers | fetched |
| SPJ | Simon Peyton Jones, "How to write a great research paper" (Microsoft Research slides) | https://www.microsoft.com/en-us/research/wp-content/uploads/2016/07/How-to-write-a-great-research-paper.pdf (landing page https://www.microsoft.com/en-us/research/academic-program/write-great-research-paper/) | verbatim |
| MK | Mensh & Kording, "Ten simple rules for structuring papers", PLOS Comput Biol 13(9): e1005619, 2017 | https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1005619 | fetched, key quotes requested verbatim |
| GS | Gopen & Swan, "The Science of Scientific Writing", American Scientist 78(6), 1990 (course reprint) | https://www.cs.columbia.edu/~djhsu/coms6998-f17/science-of-writing.pdf | verbatim |
| LS | Lipton & Steinhardt, "Troubling Trends in Machine Learning Scholarship", arXiv:1807.03341, 2018 | https://arxiv.org/abs/1807.03341 | verbatim |
| JS | Jacob Steinhardt, "Advice for Authors" (blog) | https://jsteinhardt.stat.berkeley.edu/blog/advice-for-authors | fetched |
| ICML26 | ICML 2026 Reviewer Instructions | https://icml.cc/Conferences/2026/ReviewerInstructions | fetched |
| ICML27 | ICML 2027 Reviewer Instructions | https://icml.cc/Conferences/2027/ReviewerInstructions | fetched |
| NIPS26 | NeurIPS 2026 Paper Checklist | https://neurips.cc/public/guides/PaperChecklist | fetched |
| WIKI | Wikipedia, "Wikipedia:Signs of AI writing" (WikiProject AI Cleanup), state of December 2026, plus the Style subpage | https://en.wikipedia.org/wiki/Wikipedia:Signs_of_AI_writing ; https://en.wikipedia.org/wiki/Wikipedia:Signs_of_AI_writing/Style | verbatim (raw wikitext) |
| RUS | Russell, Karpinska & Iyyer, "People who frequently use ChatGPT for writing tasks are accurate and robust detectors of AI-generated text", ACL 2025 | https://aclanthology.org/2025.acl-long.267/ | verbatim (PDF) |
| REIN | Reinhart et al., "Do LLMs write like humans? Variation in grammatical and rhetorical styles", PNAS 122(8), 2025 (arXiv:2410.16107) | https://arxiv.org/html/2410.16107v2 | fetched |
| LIANG | Liang et al., "Mapping the increasing use of LLMs in scientific papers", 2024 (arXiv:2404.01268) | https://arxiv.org/html/2404.01268 | fetched |
| KOBAK | Kobak et al., "Delving into LLM-assisted writing in biomedical publications through excess vocabulary", Science Advances 11(27), 2025 (arXiv:2406.07016) | https://arxiv.org/html/2406.07016 | fetched |
| ROUG | Rougier, Droettboom & Bourne, "Ten Simple Rules for Better Figures", PLOS Comput Biol 10(9): e1003833, 2014 | https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1003833 | fetched |
| CALT | Caltech Hixon Writing Center, "Composing effective figure captions in scientific articles and posters" (2024) | https://writing.caltech.edu/documents/27629/HWC-FigureCaptionHandout.1-2024.pdf | verbatim |
| MIT | MIT Communication Lab (AeroAstro), "Figure Design" | https://mitcommlab.mit.edu/aeroastro/commkit/figure-design/ | fetched |

Not reached: the Nature formatting guide (redirects to a login page) and the Science Advances and
PNAS publisher pages (HTTP 403). The arXiv versions of the last two were used instead.

---

## 1. Narrative and structure

### 1.1 The paper is one story with one to three claims

- NANDA: a paper is "a short, rigorous and evidence-based technical story you tell, with a takeaway
  the readers care about." Aim for "one to three specific novel claims" that "fit together in a
  cohesive theme." "The north star of a paper is ensuring the reader understands and remembers the
  narrative."
- NANDA, process: "The first step is to compress your research into these claims." Write down "the
  1-3 concrete claims you believe to be true", then the motivation ("Why should anyone care about
  this work?"), then expand. Expect to cut material, because otherwise "something else will get
  dropped, which may have been far more important."
- SPJ: "Your paper should have just one 'ping': one clear, sharp idea." "You may not know exactly what
  the ping is when you start writing; but you must know when you finish." "If you have lots of
  ideas, write lots of papers." "Many papers contain good ideas, but do not distil what they are."
- MK Rule 1: "Focus on a single message." Readers should be able to state the main contribution a
  year after reading; revisit the title as the reminder of what the text must support.
- NANDA distinguishes the two kinds of claim and their evidence bar: existence ("We found at least one
  example where X happens", where "one example suffices, if it's a trustworthy result") versus
  systematic ("X generally happens across a wide range of contexts"). Say which kind each claim is.

### 1.2 Whiteboard order: problem, why it matters, gap, idea, evidence, comparison

- SPJ narrative flow: "Here is a problem / It's an interesting problem / It's an unsolved problem /
  Here is my idea / My idea works (details, data) / Here's how my idea compares to other people's
  approaches."
- SPJ readership pyramid for a conference paper: title (1000 readers), abstract (100), introduction
  (1 page, 100), problem (1 page, 10), idea (2 pages, 10), details (5 pages, 3), related work
  (1-2 pages, 10), conclusions (0.5 pages).
- NANDA: "tons of people read the title of your paper, many read the abstract, some read the
  introduction/skim the figures, and occasionally they read the whole thing." Spend roughly equal time
  on the abstract, the introduction, the figures, and everything else.
- MK Rule 9: "The title, abstract, and figures are viewed by far more people than the rest of the
  paper."
- JS: "most reviewers are going to give up about halfway through Section 1." "Don't make the reader
  wait for the payoff; spell it out in the introduction."
- MK Rule 3 (context-content-conclusion at every scale): introduction = context, results = content,
  discussion = conclusion.
- MK Rule 4: "Only the central idea of the paper should be touched upon multiple times." Otherwise
  each subject is covered in one place, to avoid zig-zagging between topics.

### 1.3 Abstract

- MK Rule 5: tell a complete story. Context goes from the broad field to the gap: "The context must
  communicate to the reader what gap the paper will fill." "The content ('Here we') first describes
  the novel method or approach that you used to fill the gap or question", then the main results.
  The conclusion answers the question the gap raised. Do not give results before the reader can
  interpret them.
- NANDA sentence roles: open with something uncontroversial that places the work; then the need or
  gap; "Sentence 3: State the crucial contribution of this paper and why it is exciting"; then
  evidence and its standard; "Try to have 1 sentence per idea"; "Abstracts should be as accessible as
  possible."
- JS: "The first sentence / phrase should be something that all readers will agree with." The second
  should be "something that many readers would find surprising" but follow from the first. Leading
  with the surprising claim "will tend to go over reader's heads."
- SPJ: abstract of four sentences (a ceiling for the core message, not a rule for ICML length).

### 1.4 Introduction

- SPJ: "The introduction (1 page): Describe the problem. State your contributions. ...and that is
  all." "Use an example to introduce the problem."
- SPJ "Molehills not mountains": the "Yawn!" opening is "Computer programs often have bugs. It is very
  important to eliminate these bugs [1,2]. Many researchers have tried [3,4,5,6]. It really is very
  important." The "Cool!" opening is "Consider this program, which has an interesting bug. <brief
  description>. We will show an automatic technique for identifying and removing such bugs."
- JS: avoid stock openings such as "much recent interest" and "increasingly important"; they are vague
  and hedge the significance. Explain first why the problem should be considered. If the result is
  strong, "then say that, rather than being humble".
- MK Rule 6: an introduction funnel of "progressively more specific paragraphs that culminate in a
  clear exposition of what is lacking." "The gap statement sets the reader's expectation for what the
  paper will deliver." The last paragraph previews how the results fill the gap. No broad literature
  review here.
- NANDA paragraph order: context, technical background, key contribution, "our case" (the strongest
  evidence), impact; end with a contributions list of "concise descriptions of your key claims."
- SPJ contributions: "Write the list of contributions first." "The list of contributions drives the
  entire paper: the paper substantiates the claims you have made." "Contributions should be
  refutable": "We describe the WizWoz system. It is really cool" (No) versus "We prove that the type
  system is sound, and that type checking is decidable (Section 4)" (Yes).
- SPJ evidence: "Check each claim in the introduction, identify the evidence, and forward-reference it
  from the claim."
- SPJ: no "The rest of this paper is structured as follows. Section 2 introduces..." paragraph. "Instead,
  use forward references from the narrative in the introduction."

### 1.5 Body, related work, discussion

- NANDA: "For section and subsection you should have a clear answer for how it contributes to the
  narrative."
- MK Rule 7: turn the results into "a sequence of declarative statements that become the headers of
  subsections within the results section and/or the titles of figures." "Each paragraph convinces the
  reader of the answer given in its last sentence"; it opens with the question it addresses.
- SPJ: "Conveying the intuition is primary, not secondary." "Introduce the problem, and your idea,
  using EXAMPLES and only then present the general case." "Do not recapitulate your personal journey of
  discovery... choose the most direct route to the idea."
- SPJ and NANDA: related work goes late (SPJ "Related work: later"), unless it is needed to motivate
  the paper (NANDA). SPJ reasons: the reader cannot parse compressed trade-offs before knowing the
  problem, and alternatives "get between the reader and your idea." Be generous: "Giving credit to
  others does not diminish the credit you get from your paper."
- NANDA: "be extremely clear about what is and is not novel."
- MK Rule 8: the discussion opens with the key findings and their meaning, then paragraphs that each
  start with a weakness or strength, then how the field moves forward.
- JS: the conclusion holds material that did not fit the introduction and "open questions that you'd
  like other researchers to think about." NANDA finds conclusions often redundant if the introduction
  is strong.
- MK Rule 9: "Make an outline": one informal sentence per planned paragraph, and check each paragraph's
  role before polishing words. MK Rule 10: "trashing entire paragraphs and rewriting is a faster way to
  produce good text"; if you cannot outline the paper to a colleague in a few minutes, readers cannot
  follow it either.

### 1.6 Evidence and claims (Lipton and Steinhardt)

- LS trend 1, explanation versus speculation: papers "offer speculation in the guise of explanations".
  Remedy: separate them. The dropout paper is the positive example: "a designated 'Motivation' section
  clearly quarantines this discussion."
- LS trend 2, sources of gains: proposing several changes without ablation "misleads readers to believe
  that all of the proposed changes are necessary." "Three practices that are common in the strongest
  empirical papers are error analysis, ablation studies, and robustness checks."
- LS authors: "ask 'what worked?' and 'why?', rather than just 'how well?'" "raw headline numbers
  provide limited value for scientific progress absent insight into what drives them."
- LS test for any explanation or theorem: "Would I rely on this explanation for making predictions or
  for getting a system to work?"
- LS trend 3, mathiness: "the use of mathematics that obfuscates or impresses rather than clarifies";
  "Spurious theorems are common culprits."
- LS trend 4, language: suggestive definitions (coined terms with colloquial connotations, e.g.
  anthropomorphic names), overloaded technical terms (e.g. "deconvolution", "covariate shift"), and
  suitcase words ("interpretability", "generalization") that pack several meanings.
- LS: "being clear about which problems are open and which are solved" helps readers and follow-up
  work.
- NANDA: scale wording to evidence ("compelling/suggestive/tentative evidence"); "Avoid the trap of
  overclaiming or ignoring limitations"; red-team the narrative ("Assume you've made a mistake - what is
  that mistake?"); strongest possible baselines; do not use p < .05 as a threshold.

### 1.7 What ICML and NeurIPS reviewers are told to check

- ICML26 Presentation (scored 1-4): "Is the submission clearly written and well structured?" and
  whether the "overall narrative is easy to follow." Does the paper "properly position itself in the
  context of prior/concurrent literature and clearly discuss how it differs?"
- ICML26 Soundness: "Are claims well supported (e.g., by theoretical analysis or experimental
  results)?" "Soundness is distinct from impact." Are authors "careful and honest about evaluating
  both the strengths and weaknesses of their work?" Reviewers check that empirical claims follow from
  the results.
- ICML26 Originality: "originality does not necessarily require introducing an entirely new method";
  work can offer "new insights, deepen understanding, or highlight important properties of existing
  methods". Contributions must be "clearly distinguished from closely related literature".
- ICML26/27: authors may use LLMs but are responsible for all content; reviewers can report
  "low-quality AI-generated content (AI slop)" through the ethics form.
- ICML27 Limitations: "Authors should be rewarded rather than punished for being up front about the
  limitations of their work."
- NIPS26 checklist: "Do the main claims made in the abstract and introduction accurately reflect the
  paper's contributions and scope?" On limitations: "Reviewers will be specifically instructed to not
  penalize honesty concerning limitations." On error bars: "The factors of variability that the error
  bars are capturing should be clearly stated" and "It should be clear whether the error bar is the
  standard deviation or the standard error of the mean."

---

## 2. Paragraph and sentence craft

### 2.1 Gopen and Swan: reader expectations [verbatim]

Their seven principles, quoted:

1. "Follow a grammatical subject as soon as possible with its verb."
2. "Place in the stress position the 'new information' you want the reader to emphasize."
3. "Place the person or thing whose 'story' a sentence is telling at the beginning of the sentence, in
   the topic position."
4. "Place appropriate 'old information' (material already stated in the discourse) in the topic
   position for linkage backward and contextualization forward."
5. "Articulate the action of every clause or sentence in its verb."
6. "In general, provide context for your reader before asking that reader to consider anything new."
7. "In general, try to ensure that the relative emphases of the substance coincide with the relative
   expectations for emphasis raised by the structure."

Further points from the same article:

- Sentence length: "A sentence is too long when it has more viable candidates for stress positions
  than there are stress positions available." They reject word-count limits: "We have seen 10-word
  sentences that are virtually impenetrable and... 100-word sentences that flow effortlessly".
- Logical gaps: "When old information does not appear at all in a sentence, whether in the topic
  position or elsewhere, readers are left to construct the logical linkage by themselves." This is the
  mechanism behind choppy, list-like prose (see 3.3).
- Whose story: when the topic position "changes in every sentence", readers "cannot tell whose story
  the passage is." Keep the same actor in the topic position across a paragraph.
- Verbs: in their weak example the verbs are "is... is... are presumed to be... has"; the revision
  makes the actions ("limits", "inhibited", "destabilized") the verbs.
- "the misplacement of old and new information turns out to be the No. 1 problem in American
  professional writing today", because writers rush to record the new thought first.
- These are principles, not rules: "Slavish adherence to them will succeed no better than has slavish
  adherence to avoiding split infinitives". Revising structure also exposes gaps in the science: "the
  structure of the prose becomes the structure of the scientific argument."

### 2.2 Paragraph shape (Mensh and Kording)

- MK Rule 3: "the first sentence defines the topic or context"; the body adds content; "the last
  sentence provides the conclusion to be remembered."
- MK Rule 2: "Write for flesh-and-blood human beings who do not know your work"; define terms; avoid
  abbreviations; "Do your best to minimize the number of loose threads that the reader has to keep in
  mind at any one time."
- MK Rule 4: "Resist the temptation to use a different word to refer to the same concept." Use
  parallel sentence structure for parallel points. Do not interrupt related sentences with unrelated
  material.

### 2.3 Word and sentence choices

- SPJ: active voice. "It can be seen that..." becomes "We can see that..."; "34 tests were run"
  becomes "We ran 34 tests".
- SPJ: simple, direct words. "Endeavour to ascertain" becomes "Find out"; "On an annual basis"
  becomes "Yearly"; "It could be considered that the speed of storage reclamation left something to be
  desired" becomes "The garbage collector was really slow."
- NANDA: "Use simple language wherever possible"; jargon only "where the jargon is needed to precisely
  convey your meaning." "Verbosity and overly complex language and jargon is actively detrimental to
  your paper's prospects."
- JS: "Choose your words carefully so that you say what you mean to say" (e.g. "accuracy" or "speed"
  instead of "performance"); no "complex run-on sentences"; consistent phrasing; author as subject in
  citations ("Smith (2001) shows that...").
- NANDA, illusion of transparency: "You have tons of context, your reader does not."

---

## 3. Signs of AI-generated text

### 3.1 What the sources document

**Wikipedia "Signs of AI writing" [verbatim, December 2026 state].** The page calls itself
descriptive: "observations, not rules", and warns: "Please do not merely treat these signs as the
problems to be fixed; that could just make detection harder." Its core explanation is regression to
the mean: models "omit specific, unusual, nuanced facts... and replace them with more generic,
positive descriptions", so "The subject becomes simultaneously less specific and more exaggerated."

Current signs (content and language):

- Undue emphasis on significance: "stands/serves as", "is a testament/reminder", "a
  crucial/pivotal/vital/significant/key role/moment", "underscores/highlights its
  importance/significance", "reflects broader", "setting the stage for", "represents/marks a shift",
  "evolving landscape", "focal point", "deeply rooted".
- Superficial analyses: present-participle tails such as "highlighting/underscoring/emphasizing ...",
  "ensuring ...", "reflecting/symbolizing ...", "contributing to ...", "fostering ...", "enhancing ...",
  "valuable insights", "align/resonate with".
- Vague connection: "in connection with", "connected with/to", "associated with", instead of stating
  the relation.
- Vague attributions: "Experts argue", "Observers have cited", "Industry reports".
- Outline-like conclusions: "Despite its... faces several challenges...", "Future Outlook" sections
  ending in a vaguely positive assessment.
- AI vocabulary, by era: 2023 to mid-2024 "Additionally, boasts, bolstered, crucial, delve, emphasizing,
  enduring, garner, intricate/intricacies, interplay, key, landscape, meticulously, pivotal, underscore,
  tapestry, testament, valuable, vibrant"; mid-2024 to mid-2025 "align with, bolstered, crucial,
  emphasizing, enhance, enduring, fostering, highlighting, pivotal, showcasing, underscore, vibrant";
  mid-2025 to mid-2026 "emphasizing, enhance, highlighting, showcasing". A mid-2026-on list ("challenge,
  clearer, dependable, echoed, foster, leverage, matters, multifaceted, practical, prioritize, quietly,
  steady, universally", "with much more period and comma usage and shorter sentences around a strict
  8–20 word limit") is tagged on the page itself as "Unreliable source?" **[treat as unverified]**.
- Avoidance of "is/are": "serves as/stands as/marks/functions as/operates as/represents",
  "boasts/features/maintains/offers". One cited study found "an over 10% decrease in the usage of the
  words is and are in academic writing in 2023".
- Negative parallelisms: "Not only ... but ...", "It is not just ..., it's ...", "It's not ..., it's
  ...", "no ..., no ..., just ...", and the reversed "Y rather than X", "particularly common in recent
  LLM output". The effect is prose that reads "as though it is clearing up a common misconception".
- Rule of three: "adjective, adjective, adjective" or "short phrase, short phrase, and short phrase",
  used "to make superficial analyses appear more comprehensive."
- Hedging disclaimers: mid-2026 onward the "rather than" form ("should be treated as ... rather than as
  ..."); 2024-2025 source-availability hedges ("aren't widely documented"); 2023-2024 didactic "it's
  important to note".
- Style: title case in headings; "Overuse of boldface", including bolding "every instance of a chosen
  word or phrase, often in a 'key takeaways' fashion"; "inline-header vertical lists" (a bullet, then
  a bold header, a colon, then text); small tables that "could be better represented as prose"; emoji
  as formatting; curly quotes.

Historical or weak signs (less frequent in current models, still worth removing):

- Section summaries: "In summary", "In conclusion", "Overall", and paragraphs that end by restating
  their idea.
- Promotional language (2023-2025): "boasts a", "vibrant", "rich", "groundbreaking".
- Em dashes (2022-September 2026): used "where humans are more likely to use commas, parentheses,
  colons", "in a formulaic, pat way, often mimicking 'punched up' sales-like writing", usually spaced.
  "A July 2026 study found that of contemporary models only Claude used em dashes more than professional
  writers." The page adds that newer models are hard-coded against em dashes, so output now leans on
  commas and periods "more likely now than even human text" (tagged "citation needed"
  **[unverified]**).
- Elegant variation: older models' repetition penalty swaps synonyms for one referent.

Signs of human writing (what models under-produce): "Simple is/has phrases"; plain verbs ("wrote" not
"authored", "used" not "utilized", "tried" not "attempted"); "Superlative or definitive statements,
such as one of the best, is the only, was the first"; "Qualifiers and intensifiers, such as very,
perhaps, tends to"; small wordy constructions ("in order to", "the fact that").

Ineffective indicators on their own: perfect grammar, formal or "fancy" prose in general, transition
words in isolation ("Additionally", "Consequently", "Notably"), mixed registers.

**Russell, Karpinska and Iyyer, ACL 2025 [verbatim].** Five annotators who use LLMs for writing,
voting together, misclassified "only 1 of 300 articles", better than most automatic detectors and
robust to paraphrasing and "humanizing". Clue categories and how often they appeared in the experts'
explanations (Table 17):

- Vocabulary 53.1%: "specific words and phrases... repetitive, unnatural, or overly complex wording."
- Sentence structure 35.9%: "predictable patterns (e.g., high frequency of 'not only . . . but also
  . . . ', or consistently listing three items), while human-written sentences vary more in terms of
  length."
- Grammar and punctuation 24.8%: AI text "usually grammatically perfect (also avoiding dashes and
  ellipses)".
- Originality 23.7%: "straightforward, 'safe,' and lacking in surprises".
- Clarity 19.5%: "lacks concise flow by over-explaining or including irrelevant details, effectively
  'telling' rather than 'showing'."
- Formatting 15.0%: "overly consistent (e.g., fully capitalized headings, bolded lists, paragraphs of
  similar length)."
- Conclusions 13.1%: "repetitive and overly optimistic summaries".
- Formality 12.3%, tone 9.3% ("consistently neutral or positive"), introductions 7.3% ("generic"),
  factuality 7.2%.

Their detection guide also notes: "AI-generated sentences often follow the complex sentence structure,
with multiple dependent and independent clauses, while human writing contains more of a mixture of
simple, complex, and compound sentences"; "When AI makes lists, it typically uses the format of
creating a bold header per bullet point, followed by a colon"; "AI-generated conclusions are often
overly long and summarize everything that has already been written". Their vocabulary table includes
nouns (aspect, challenges, landscape, multifaceted, nuance, realm, roadmap, significance, tapestry,
testament, toolkit), verbs (delve, elevate, empower, enhance, ensure, foster, harness, highlights,
navigate, resonate, seamlessly, underscores), adjectives (comprehensive, critical, crucial, essential,
groundbreaking, key, meaningful, paramount, pivotal, powerful, profound, robust, seamless, significant,
transformative, valuable), adverbs (additionally, moreover, successfully) and phrases ("in conclusion",
"in summary", "it's crucial to", "it's important to note", "it's not about ___ it's about ___", "not
only ___ but also", "paving the way", "to mitigate the risk", "when it comes to").

**Reinhart et al., PNAS 2025 [fetched].** Using Biber's feature set, instruction-tuned models differ
from humans more than base models do. GPT-4o uses present participial clauses at 5.3 times the human
rate (instruction-tuned models at "2 to 5 times"), "that" clauses as subject about 2.6 times,
nominalizations about 2.1 times, phrasal coordination about 1.9 times, and agentless passives at about
half the human rate. Most overused words for GPT-4o include "tapestry", "intricate", "underscore",
"amidst", "palpable". Conclusion: LLMs "struggle to match human stylistic variation."

**Liang et al., 2024 [fetched].** Across 950,965 papers (2020 to February 2024), the estimated share of
LLM-modified sentences grew fastest in computer science: 17.5% of abstract sentences and about 15% of
introduction sentences by February 2024. Higher use correlated with first authors who post preprints
often, more crowded fields, and shorter papers (17.7% versus 13.6% for abstracts of papers below and
above 5,000 words). The marker words shown are "realm, intricate, showcasing, pivotal".

**Kobak et al., Science Advances 2025 [fetched].** "at least 13.5% of 2024 abstracts were processed with
LLMs" (up to about 40% in some subcorpora). The excess words were "not content-related nouns, but rather
style-affecting verbs and adjectives": rare ones such as "delves", "underscores", "showcasing" and
common ones such as "potential", "findings", "crucial".

### 3.2 Tells that matter in a scientific paper, with replacements

| Tell | Source | Replace with |
|---|---|---|
| Style vocabulary: delve, intricate, pivotal, crucial, showcase, underscore, highlight (verb), enhance, foster, leverage, landscape, realm, robust, comprehensive, valuable insights, notably, additionally, moreover | WIKI, RUS, LIANG, KOBAK, REIN | The plain verb that names the action and its object: "reduces error by 12%", "uses", "shows", "is". If no specific claim remains after the swap, delete the sentence. |
| Significance puffery: "plays a key role", "underscores the importance of", "marks a shift", "has important implications for" | WIKI | The concrete consequence, with a number or an example of who does what differently. |
| Trailing participle clause: ", highlighting...", ", ensuring...", ", suggesting that..." | WIKI, REIN (2-5x human rate) | A second sentence with its own subject and finite verb, or cut the tail. |
| "serves as", "acts as", "represents", "features", "offers" | WIKI | "is", "has". |
| Negative parallelism: "not X but Y", "not only X but also Y", "Y rather than X", "the question is not X, it is Y" | WIKI, RUS | State Y. Mention X only if a cited paper or a likely reader holds X, and then name who. |
| Triplets: three adjectives, three nouns, three short clauses | WIKI, RUS | As many items as the evidence supports, usually one, named precisely. |
| Vague relation: "associated with", "connected to", "relates to", "in the context of" | WIKI | The actual relation: causes, predicts, correlates with (r = ...), bounds, is a special case of. |
| Didactic frame: "It is important to note that", "It is worth noting", "Notably," | WIKI, RUS | Delete the frame. If the point matters, give it its own sentence and put it in the stress position (GS). |
| Paragraph-ending restatement; "In summary", "Overall", "Taken together" | WIKI, RUS | End each paragraph on its specific conclusion (MK Rule 3). Make the conclusion add open questions (JS), not a recap. |
| Bold inline headers, "**Finding 1:**" lists, bold key-takeaway phrases, title-case headings, tiny tables that should be sentences | WIKI Style, RUS | Prose paragraphs with a topic sentence. Sentence-case headings that state a claim (MK Rule 7). Bold only for defined terms if at all. |
| Spaced or frequent em dashes | WIKI (weak alone) | Comma, parentheses, colon, or a new sentence. Do not over-correct into commas and periods only. |
| Synonyms for one concept (elegant variation) | WIKI, MK Rule 4, JS | One term, defined once, used every time. |
| Generic opening: "X has attracted much recent interest", "is increasingly important" | JS, SPJ, RUS | A concrete instance of the problem in the first paragraph (SPJ "Use an example to introduce the problem"). |
| Signposting: "The rest of this paper is organized as follows", "In this section we" | SPJ | Forward references attached to claims: "(Section 4)". |
| Over-explaining, telling not showing | RUS (clarity) | Show the example, the number or the figure, then stop. |
| Uniform rhythm: paragraphs of equal length, sentences of equal length and shape | RUS (formatting, sentence structure), REIN | Let length follow content. A paragraph that makes one point can be three sentences; one that walks through an argument can be eight. |
| Coined suggestive or anthropomorphic names; overloaded terms | LS | Sober descriptive names. Use established terms only in their established sense. |
| "Optimistic vague conclusion" | RUS, WIKI | A last sentence that states the finding and its limit. |

### 3.3 The opposite failure: choppy, list-like prose

Over-correcting against long, ornate AI sentences produces its own recognisable texture: short
declarative sentences of similar length, no connectives, numbers stacked without interpretation, and a
hedge on every claim. What the sources say about each part:

- **No connective logic.** GS: when old information is missing from a sentence, "readers are left to
  construct the logical linkage by themselves." Fix: start each sentence with the old information that
  links back to the previous one, and state the relation in a connective that carries logic ("because",
  "so", "but", "which means", "as a result"). Additive fillers ("Moreover", "Additionally",
  "Furthermore") do not count; they are flagged as AI vocabulary (RUS, WIKI).
- **Same length, same shape.** RUS: "human-written sentences vary more in terms of length"; their guide
  says humans write "a mixture of simple, complex, and compound sentences." GS: length is not the
  problem; a sentence is too long only when it has more candidates for emphasis than stress positions.
  WIKI reports (with a reliability flag) that the newest models write short sentences in an 8-20 word
  band with more commas and periods than humans. Fix: merge a sentence that only qualifies the previous
  one; keep a short sentence where the point deserves its own stress position.
- **Numbers without interpretation.** LS: "raw headline numbers provide limited value for scientific
  progress absent insight into what drives them"; ask "what worked?" and "why?". MK Rule 7: each results
  paragraph ends with the answer. Fix: in running text, one number per claim, with its comparison and
  what it means; the rest go to a table.
- **Hedges everywhere and defensive disclaimers** ("we do not claim", "this should be read as X rather
  than Y"). WIKI lists "rather than" disclaimers as the current hedging form. NANDA: match the strength of
  the wording to the evidence. ICML27 and NIPS26: limitations stated openly are rewarded, not punished.
  LS: quarantine speculation in a labelled place. Fix: state each claim at the strength its evidence
  supports, once; collect scope limits in one limitations paragraph; delete pre-emptive denials of claims
  nobody made.
- **Captions that narrate methods.** See 4.3. MIT: "Don't make it too long, otherwise readers will skip
  it."
- **List-shaped paragraphs.** WIKI and RUS both flag bold-header lists. MK Rule 3 gives the alternative:
  context sentence, content, conclusion sentence.

---

## 4. Figures and captions

### 4.1 Ten Simple Rules for Better Figures (Rougier, Droettboom and Bourne)

1. Know your audience: identify "as early as possible in the design process, the audience and the
   message."
2. Identify your message: "clearly identify the role of the figure, i.e., what is the underlying
   message". The message drives the design.
3. Adapt the figure to the medium: print figures differ from slide figures.
4. Captions are not optional: "The caption explains how to read the figure and provides additional
   precision for what cannot be graphically represented."
5. Do not trust the defaults: "they are good enough for any plot but they are best for none." "All
   plots require at least some manual tuning of the different settings to better express the message".
6. Use colour effectively: "Is there any reason this plot is blue and not black?" No rainbow or jet
   colormaps; colour-blind-safe choices.
7. Do not mislead: labels, ticks and "the full range of values when relevant"; no distorted scales, pie
   or 3-D charts.
8. Avoid chartjunk: "all the unnecessary or confusing visual elements found in a figure", including
   "too many colors, too many labels, gratuitously colored backgrounds, useless grid lines".
9. Message trumps beauty.
10. Get the right tool.

### 4.2 Figure 1 and the figure set

- NANDA: "It can work well to combine several key graphs into one figure and make it your figure 1." A
  good first figure is one that "would catch people's eye" as the first image of a thread. Ask: "What
  exactly is the information I would like someone to take away from this?"
- NANDA: "Ideally the reader will understand everything from just the figure _and_ just the caption."
  Readable axis titles and ticks; a clear legend; "Avoid having reds and greens conveying key
  information"; sequential colour scales for one-signed data, diverging scales centred on zero when zero
  means something.
- MK Rule 7: "figures are often viewed by readers who skip directly from the abstract". Results are a
  chain of declarative statements that can serve as figure titles.
- MIT: "Never just use color to differentiate data in plots"; pair colour with symbols; put legends
  where "the reader doesn't have to look back and forth to match colors"; remove data that does not
  support the point; "unnecessary gridlines or axis labels can clutter a figure."
- **What makes figures look auto-generated [not verified at a primary source].** I found no study or
  guide that lists tells of agent-made figures. The supported points are ROUG Rule 5 (untuned defaults)
  and Rule 8 (chartjunk), plus vendor pages saying the default matplotlib font (DejaVu Sans) and style are
  recognisable. The standing house rule recorded on 2026-12-15 treats the in-plot annotation layer as the
  main tell: explanatory notes, arrows and "better" markers, call-outs, value labels on marks, per-panel
  mini legends, text in series colours, many near-identical font sizes, bold beyond panel letters. That
  rule follows the user's judgement and the journal norm that explanation belongs in the caption.

### 4.3 Captions

- MK Rule 7: "the title of the figure should communicate the conclusion of the analysis" and "the legend
  should explain how it was done".
- MIT: "The figure title directly states the main message of the data, instead of a general
  description." "Craft the caption to state the message and a high-level description of what was done to
  obtain data in the figure." "Design the figure and caption to be self-contained." "Don't make it too
  long, otherwise readers will skip it."
- CALT anatomy [verbatim]: announcement ("Figure 1."); orienting statement, which is either what the
  figure conveys or "a summary statement that highlights the key finding being shown in the figure" and
  "should not simply repeat the labels on figure axes"; panel identification statements; symbol key
  (for three or fewer groups the symbols can be named in the caption); definitions of uncommon
  abbreviations; experimental conditions (optional, "a brief overview"); guiding narrative (optional,
  field-dependent); statistics, without repeating what the figure shows and without explaining common
  displays such as box plots. Their journal example opens with the finding: "Sphagnum photosynthesis
  exhibits reverse sensitivity to CO2." It then states what is plotted, the conditions, what the marks
  and error bars are, and n.
- NIPS26: state whether error bars are SD or SE and which sources of variability they capture.
- Distilled order for an ML caption: (1) one sentence that states the finding; (2) what is plotted: axes,
  marks, groups, uncertainty and n; (3) only the method detail needed to read the plot, with a pointer to
  the section that holds the rest. Interpretation beyond the stated finding belongs in the text.
- Length: I found no verified numeric norm for ML conference captions. The Nature formatting guide, which
  sets one for that journal, was behind a login redirect **[not verified]**. MIT's advice that readers
  skip long captions is the only length guidance reached.
- In a two-column ICML paper the finding usually sits in the caption's first sentence rather than as a
  title inside the plot. This is my reading of venue convention **[not verified]**.

---

## 5. Caveats

- The Wikipedia page is a field guide for encyclopedia text. It says some signs "may not apply in a
  non-Wikipedia context" and that the signs are symptoms: removing them without fixing vague or
  unsupported content only makes detection harder. For a paper, the underlying problem these tells point
  to is missing specificity: claims with no number, relation or example attached.
- Word lists shift with model generations (WIKI, LIANG, KOBAK). Removing listed words is necessary but
  not sufficient. Experts also judged originality, clarity and structure (RUS).
- Gopen and Swan and Lipton and Steinhardt both present their advice as heuristics. Gopen and Swan:
  "any reader expectation can be violated to good effect."
