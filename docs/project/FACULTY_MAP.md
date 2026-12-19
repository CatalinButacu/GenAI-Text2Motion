# A33-T12 faculty submission map | 2026-12-19

Use [docs/paper/faculty/main.tex](../paper/faculty/main.tex) as the submission entry point. Resolve its inputs relative to `docs/paper/faculty/`. [thesis.tex](../paper/thesis.tex) is the eight-chapter working manuscript. Its text is candidate material. The [owner-approved A34 section](../paper/FINAL_PAPER.md#a34-evidence-for-a33-t11--2026-12-19) controls all comparisons. No TeX content moved in T12.

## Faculty evidence

The [faculty graduation page](https://ac.tuiasi.ro/studenti/didactic/finalizare-studii/) links the [structure sheet v1.0, 3 March 2025](https://ac.tuiasi.ro/wp-content/uploads/2025/10/Structura-proiectului-de-diplom%C4%83-v1.0.pdf). Checked its text against the local sheet and [checklist](THESIS_TEMPLATE.md). Local PDF SHA-256 prefixes under `docs/template/` are `b1cdf35205901109` (structure) and `6735fb4c808fe4e4` (2026 v0.99 sample). The informal text note explains the design sequence only.

- Sheet p. 1 confirms checklist §§1–2. The 30-page cap excludes the abstract, bibliography and annexes. Chapters 1–4 have approximate budgets of 2, 5, 14 and 7 pages. Chapter 5 has a two-page maximum. The one-page abstract needs 150–250 words and 5–7 keywords.
- Sheet pp. 1–2 cover comparison, gaps, requirements, applicable design details and tests. Include communication limits and security where relevant. Identify untested properties explicitly. Sheet p. 3 covers conclusions, all sources including websites, and project-specific annex content.
- Sample chapters 1 and 5 allow references to existing illustrations, tables and listings but prohibit inserting them there. Conclusions introduce no new results or interpretations. Chapter 2 recommends explaining how citations relate to this project. The caption and numbering examples in chapters 2–3 guide typesetting. The sample's Anexe section makes annexes conditional and numbers them consecutively in Arabic numerals outside the chapter sequence. Software and hardware are content categories. Neither source fixes hardware as the second annex.

## Manuscript destinations

Each source is under `docs/paper/chapters/`. All destinations below are under `docs/paper/faculty/chapters/` and already have inputs in `main.tex`. Numbers in the right column refer to faculty chapters.

| Source | Destination | What belongs there |
|---|---|---|
| 00_abstract.tex | 00_rezumat.tex | Write last. Include the approved question, method, results and limits. The root supplies the heading. |
| 01_chapter.tex | 01_introducere.tex | Motivation, use cases, objectives, approach and five-chapter outline. |
| 02_chapter.tex | 02_fundamentare.tex | Representation, tokenization, generation and streaming alternatives. Verify sources and novelty before retaining claims. |
| 03_chapter.tex | 03_solutia_propusa.tex and 04_testare.tex | 3 describes the representation and preprocessing. 4 documents actual splits, normalization population, selection, scoring, test access and resampling units. |
| 04_chapter.tex | 03_solutia_propusa.tex and 04_testare.tex | 3 explains causal FSQ and RVQ. 4 reports validation selection and paired joint error. Exclude historical sweeps. |
| 05_chapter.tex | 03_solutia_propusa.tex and 04_testare.tex | 3 describes both generators. 4 gives matched training, selection, short-clip estimates and uncertainty. FID remains inconclusive. |
| 06_chapter.tex | 03_solutia_propusa.tex and 04_testare.tex | 3 covers state equations, decoder, policies and studio design. 4 covers launch, use, prompt delivery, ten-minute tests, state and timing boundaries. |
| 07_chapter.tex | 04_testare.tex and 05_concluzii.tex | Discuss overlap, one seed, eight paired draws, possible rehearsal and horizon in 4. Summarize consequences in 5. |
| 08_chapter.tex | 05_concluzii.tex | Answer the approved question, assess objectives and contributions, compare findings and identify future work. |
| anexa1.tex | anexa2.tex and 04_testare.tex | Keep essential settings in 4. Repurpose annex 2 for verified A34 configuration and test details only if needed. Drop historical manifests. |
| anexa2.tex | 03_solutia_propusa.tex and anexa1.tex | Keep relevant design rationale in 3. Annex 1 holds the author's software diagrams and relevant own code. Route verified configuration details to annex 2. Omit unrelated derivations. |

Use `faculty/refs.bib` for verified entries from `cls/bib.bib`. Print the IEEE bibliography after chapter 5 and before annexes. The root supplies both annex headings. Replace the hardware heading and boilerplate if retaining annex 2, otherwise remove its heading and input together.

## Checks still due before submission

The sample opens with a cover, title page, authenticity declaration, contents and abstract. The root has one title page, declaration, abstract, contents and figure/table lists. Reconcile these differences, the FSQ-focused title, coordinator placeholder, declaration fields, session year and language before submission. The sheet does not settle the English-language choice or exact front matter.

The root and `cls/facultate.sty` specify 12 pt, A4, 2 cm margins, single spacing and IEEE via Biber. Verify the embedded font because `mathptmx` alone does not establish Times New Roman. T12 checks source structure only. Pagination, references, placeholders and the compiled PDF remain for T21–T22.
