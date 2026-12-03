# Personal Intelligence Lab

A research project that tries to put one person's life knowledge into the weights of an open language model (currently Qwen3.8-27B), and to teach that model to search the person's own archive for everything it does not remember.

This repository contains only this document. Code, data, prompts, evaluation sets and trained adapters are not published; the reasons are in [What is not published](#8-what-is-not-published-and-why). Everything below is described at the level of concepts, methods and aggregate numbers. Where an example helps, it is invented and marked as fictional.

## 1. The idea

The target is a personal LoRA adapter on an open-weight base model, served in 8-bit precision and trained on two consumer 24 GB GPUs. The model speaks in the first person as the person whose life it holds (called "the owner" in this document). It should answer from memory when it knows something and search the owner's archive of messages, documents and media when it does not.

The base model is currently Qwen3.8-27B. This is a current choice, not a commitment: if a better model becomes usable, it will be adopted. The method does not depend on this model. The archive, knowledge graph, training data design and exam carry over unchanged; only the adapter would be retrained.

Why weights and not only retrieval? A search system finds documents that match a question. It does not easily connect a decision from one period with a habit from another, or notice that two people played similar roles years apart. The owner's hypothesis is that knowledge held in the weights lets the model combine facts and reach conclusions in a way that looking things up does not. Retrieval stays essential for exact details. The weights are meant to carry the stable gist of a life: people, places, periods, relationships, reasons for decisions, views and how they changed.

The success measure follows from that. The goal is not a model that recites single facts on cue, but one the owner finds interesting to talk to: it should recall the right things, link them in new ways, keep remembered facts apart from its own interpretations, and say "I don't remember" when it doesn't.

## 2. The data side

### Source types

The archive covers many years of one person's digital life. By type:

| Source type | Rough scale | Notes |
|---|---|---|
| Messenger and social network exports | the largest share; tens of thousands of conversation episodes | direct messages, group chats, own posts, comments, stories, saved items |
| Email with attachments | thousands of messages, a few thousand attachments | many attachments are exact duplicates of each other or of other sources |
| Audio | thousands of recordings | transcribed by speech recognition |
| Video | thousands of clips, a share of them with speech | speech transcribed; frames handled separately |
| Photos | thousands of files | faces detected and clustered; descriptions kept as a side layer |
| Documents and files | several thousand | text layers and OCR of scans |
| Contacts | a few hundred entries | used only to link identities, not as facts |
| Interview questionnaire | dozens of answer batches, about 2,000 answer-based facts | written and spoken answers to questions prepared from the archive |

Across all text-bearing sources the searchable archive holds roughly 200,000 documents.

### How each type was processed

**Ingestion and deduplication.** Each export has its own importer that writes into one document database with time, author, participants and source. Copies of the same item (an attachment sent twice, an audio message that also exists as a separate file, a media file present in two exports) were found by content hashes, including audio hashes, and kept once.

**Speech.** Audio and video soundtracks were transcribed with a speech recognition model. Automatic language detection was wrong on a noticeable share of short or musical clips, so suspicious clips were re-run with a forced language. Forced runs turned out to produce plausible-looking text even on clips in another language, so those clips went back to automatic detection, and forced language is now used only on clips already known to be in that language. Many multi-speaker recordings have no speaker separation, which later caused attribution errors (see [Problems](#6-problems-symptoms-causes-and-fixes)).

**Photos and faces.** Faces are detected, embedded and clustered. Only faces the owner has verified count as identities; automatic matches stay candidates. Model-written descriptions of photos and video frames are kept as a separate side layer and are never used in search or as answer evidence; answers look at the original pixels. A small stratified quality check of the descriptions was done before any of them were linked to places or people.

**Embeddings and hybrid search.** Text chunks are embedded with a dedicated embedding model. Search combines a lexical leg and a vector leg, with filters by person, source and date range. Results come back as short cards: document id, source, date, author, a few hundred characters of the original, and why it matched. A document opener returns the full original with surrounding messages and explicit paging.

**Reading packs.** To turn the archive into structured knowledge, documents were grouped into reading packs (by conversation, period or source) and read by language model agents. Every finding had to carry a quote that could be checked against the source. Over about thirty reading rounds, roughly 95% of archive documents passed through a pack; the rest are derived layers that do not need reading.

**From findings to facts.** Findings without a verifiable quote were dropped. The rest went through a duplicate filter against existing facts and a significance pass, so only a small fraction became facts: one later round went from about 2,250 findings to about 100 facts. Archive-derived facts enter the graph with an explicit basis label (unconfirmed archive fact, archive fact confirmed by the owner, owner answer, public source).

**Second-model checks.** Archive facts were rechecked against their source fragments, and then against the full source text, by a second model from a different family. Checks looked for wrong speaker, irony read literally, wrong time frame and details not in the source. A model rewrite is accepted only when every word in it appears in the original statement or source, because rewriting models introduce misspelled names.

**Owner confirmation.** The owner does not review every fact. Owner review is kept for real doubts, for facts that contradict an owner answer, and for gaps only the owner can fill; these go to a small inbox of questions. An owner answer is never overwritten by an archive fact.

**Contradiction triage.** Candidate contradictions were found by pairing facts that are close in time and meaning. Two passes of model checks separated real contradictions from changes over time and from different aspects of the same thing. Real ones are marked on both facts and sent to the owner, and neither version is taught until the owner resolves them. Most have since been resolved by owner answers.

### The knowledge graph

The owner's answers to the interview questionnaire are the source of truth. Facts extracted from the archive are derived pointers: they help find the original documents, but they are not the answer. In search, a matched extracted fact points to its source documents, which the model then reads. Only the owner's own words are returned directly.

The graph as of mid-November 2026:

| Element | Count |
|---|---|
| Facts (active) | about 10,000 |
| of which owner answers or owner-confirmed | about 2,350 |
| Entities (people, places, organizations, other) | about 1,000 |
| Typed relations between entities | about 2,000 |
| Cause-and-effect links between facts | about 1,350 |
| "Was → became" links (change of the same thing over time) | about 740 |
| Episodes (one event seen in several sources) | about 490, grouping about 1,200 facts |
| Contradictions marked at first pass | 79 |

The graph is stored as plain files under version control, so every intake and cleanup pass is a commit. Recurring patterns ("how often X happens") were deliberately left out: they are analytics, not knowledge.

```
 archive exports ──► importers ──► document DB ──► embeddings + lexical index ──► search tools
        │                              │                                              ▲
        │                         reading packs                                       │
        │                       (model agents, quotes)                                │
        ▼                              ▼                                              │
 owner interview ──────────────► knowledge graph ──► core statements ──► training data
   (source of truth)          (facts, links, episodes,   (gist, levels,     D1 memory Q&A
                               contradictions)           time, form)       D2 search traces
                                                                            replay, negatives
                                                                                 │
                                                                                 ▼
                       QLoRA on 4-bit base ──► merge into bf16 ──► INT8 ──► served model
                                                                                 │
                                                       frozen exam + owner blind comparison
```

## 3. Training data design

### What counts as "core"

Not everything in the graph belongs in the weights. The core was defined with an "amnesia test": verified, stable knowledge about oneself that a person gives without looking anything up. It has six levels, loosely following autobiographical memory research:

- L0: orientation and the present
- L1: life periods and transitions
- L2: people and how relations changed
- L3: self (values, views, tastes, plans)
- L4: habits per period
- L5: key scenes and decisions, as gist only

Exact dates, quotes, message texts and counts are not core. The model should learn the rule "gist of a period: remember; exact date: check the archive".

A labelling pass grouped graph facts into first-person gist statements, merged paraphrases and attached time ranges, and its output was checked by a second model family. The result was about 4,400 core statements. The origin of a fact decides its wording, not whether it is admitted:

- owner answers become "I remember"
- owner "not sure" becomes "I think"
- a single archive document becomes "back then I wrote that…"
- model-inferred links become marked interpretation
- open contradictions are not taught at all

### Dataset parts

- **D1, knowledge from memory.** Question-answer pairs in many wordings per statement: direct questions from different entry points (time, place, person, object, outcome, reason), reverse questions, casual conversational cues, and multi-turn dialogs over small groups of related statements. A short first-person "what do I recall" thinking step comes before the answer. Facts are always taught as plain Q&A and never exist only inside a reasoning example, because facts learned only inside reasoning are recalled poorly.
- **Negatives.** "I don't remember" examples, questions about invented people and events, and false-premise questions. Their form turned out to matter a lot (see [v3](#pilot-and-v3)).
- **Reasoning over memory.** A smaller set of examples that recall two to four statements and take one or two explicit steps along graph links: comparing periods, cause, change over time. Answers have three layers: what I remember, what I conclude (marked), and what I don't know.
- **D2, search traces.** A stronger teacher model answers questions against the real archive search with the same tools the student will have. Its system prompt contains only the core the student will actually know, so it has to search for the rest. It never sees the reference answer or the graph. Traces keep the teacher's reasoning, rewritten into first-person thinking, and are judged by a model from a different family and audited again. Of about 3,450 generated traces, about 1,970 survived.
- **General replay.** The base model's own answers to a few hundred to a few thousand general prompts (explanations, advice, multi-turn chat, tool use), mixed in so the adapter does not erase general skills or shorten answers.
- **Held-out facts and a frozen exam.** About 12% of core statements, drawn as small clusters, are held out entirely. A frozen exam of about 200 questions covers recall across the period × level grid, held-out facts, false premises, invented people and composite questions along graph links. A separate "knowledge map" asks five paraphrases per trained statement to tell firmly learned facts from shaky ones. Any training row that contains exam wording or an exam pair of statements is dropped.
- **Owner blind comparison.** The main success measure: open questions from the owner and blind A/B conversation pairs (base vs adapter, same search, same material in the prompt), rated with a rubric written before any model run. The rubric covers accuracy, a new link, the wish to continue, and whether the conversation put into words something not in the archive.

### Mix composition and the reasoning behind it

The last three training mixes covered the same life period (about 270 facts), so they can be compared directly. Rows are grouped by what they teach:

- **Memory Q&A:** direct, reverse, cue-based, casual and detail questions, retellings and short dialogs about true facts.
- **False questions:** questions that carry a false detail, a whole invented event, a swapped detail, or a false premise.
- **True twins:** a minimally edited true version of a false question, which the model must confirm.
- **Contrast pairs:** one answer that separates two neighbouring episodes.
- **Search:** rows where the model calls the archive search, and full search traces.
- **Replay:** the base model's own answers to general prompts: chat, multi-turn, reasoning and tool use.

| Group | Pilot rows | v3 rows | v4 rows | Pilot loss | v3 loss | v4 loss |
|---|---|---|---|---|---|---|
| Memory Q&A | 55% | 54% | 60% | 54% | 17% | 33% |
| False questions | 20% | 11% | 16% | 8% | 2% | 12% |
| True twins | — | 8% | 12% | — | 2% | 6% |
| Contrast pairs | 9% | 11% | <1% | 7% | 4% | <1% |
| Search | 12% | 5% | 9% | 21% | 5% | 11% |
| Replay | 3% | 11% | 3% | 10% | 71% | 38% |
| Total rows | ~2,400 | ~3,800 | ~3,000 | | | |

"Loss" is the share of assistant tokens the training loss is computed on, counted with the model's tokenizer. The v3 figures are an upper bound, because the trainer skips a few percent of over-long rows.

The table shows the main lesson in one line: replay is a small share of rows but most of the update, because general answers come with long reasoning and personal answers are a sentence or two. The loss is averaged over tokens, so long rows dominate.

**False questions: decline or correct.** A false question can be answered in two ways: decline ("I don't remember that", "that didn't happen") or correct ("not X but Y"). Published work on fine-tuning shows that on questions the model does not know, its behaviour copies how unfamiliar training examples were labelled (Kang et al., 2025, "Unfamiliar finetuning examples control how language models hallucinate"). A related multimodal result (SESAME) found that a model trained only to correct false requests invents the correction, and that adding plain rejections fixes it. Our own runs agree:

- In the pilot, most false-premise answers declined, and the model accepted false details in about 17% of cases.
- In v3, nearly all of them corrected with a substitute, and acceptance rose to about 53%.

v4 therefore uses three kinds of false question:

- About 70% decline without a substitute. They add a plausible detail that the fact does not contain, or describe a plausible event that never happened.
- About 30% swap a detail that the fact does contain, and correct it with the real one. A correction is only safe where the true detail is part of the trained fact.
- A check drops "false" details that might actually be true according to other facts.

**Why a declining answer needs a reason.** Random "I don't know" labels do not teach abstention. One study rewrote a random 20% of answers to "I don't know" and saw no increase in abstention ("Sufficient context", ICLR 2025). A refusal has to be tied to something the model can tell apart, which here is a detail that is absent from a fact the model has learned.

**How many false questions.** In the published results we found, abstention data helped without harming accuracy at roughly 5–20% of the training examples:

- about 10% unanswerable tasks in "Hallucination Tax"
- about 5–10% boundary scenes per character in Character-LLM

Half the data as refusals cost accuracy or caused refusals on answerable questions (Gekhman et al., 2024; R-Tuning; Alignment for Honesty). v4 puts false questions at about 16% of rows.

**Why true twins.** Pairing false questions with near-identical true twins teaches the model to check the detail rather than reject anything that sounds like a leading question. Without twins, a model trained on many false questions learns that "you did X, right?" means "no". With them, the pairs are balanced at roughly three true for every four false.

**Why contrast pairs were nearly removed.** In v3, answers that named two neighbouring episodes side by side taught the model to blend them. Wrong answers borrowed the neighbour's details about twice as often as chance. v4 keeps at most one contrast per fact, only for the closest neighbour, and the answer names only the asked fact's distinguishing detail.

**Why so many wordings per fact.** Question-answer format is the most efficient format for LoRA memorization in recent work. Repetition matters a lot: in an earlier related experiment on a smaller model, one pass gave about 7% recall, three passes about 88% and ten passes about 98%. A model trained on one way of asking a question rarely answers the same fact asked another way. So each fact is asked from several entry points (time, place, person, object, outcome, reason) and in reverse. v4 also caps how many of the fact's words a question may repeat, so that recall from a weak cue is actually trained.

**Why short first-person thinking.** The thinking step before a personal answer is kept non-empty. Training on empty thinking blocks teaches a reasoning model to stop reasoning. The step must name the remembered detail before the answer and may contain nothing outside the fact. It reads like recalling ("I remember…, so…"), not like reading a record. Restating the question as if it were a memory is forbidden, because that was the v3 failure.

**Search rows.** Rows that show the search tool but answer from memory teach the model that the tool is never used. The probe that stopped searching had thousands of such rows and a few dozen calls. v4 restores about 150 call rows and about 110 full traces, and is meant to call search where the fact is not learned and answer directly where it is. The literature calls this "search, do not guess".

**Replay.** Replay is the base model's own answers, so the adapter is pulled back toward the base model's behaviour rather than toward a different style. The canary showed that replay is needed even for twenty facts. The literature has no measured optimum for personal facts on a reasoning model. Working values range from a few percent to one-to-one with the domain data. The plan was 35–40% of the loss, added on top of the facts rather than taken from their repetitions. The first v4 build missed that target: its builder counted whole rows, prompts included, and replay came out at about three quarters of the loss. The builder now counts loss-bearing tokens with the model's tokenizer, and the table shows the rebuilt mix. Replay is now under a hundred rows, chosen at random so that its reasoning lengths match the full replay pool.

## 4. Infrastructure

- **Shared GPUs and a job queue.** Serving and training share the same two cards. Training and evaluation jobs wait in a priority queue for free cards and get a grace period to save state when preempted.
- **QLoRA training.** The adapter is trained on a 4-bit load of the bf16 base across both cards, with loss only on assistant tokens. The loss mask comes from the official chat template's generation markers, and a preflight check confirms that system, user and tool-result tokens stay outside it. Probes used rank 16, with long examples capped to fit memory.
- **Merge and requantize.** The serving engine cannot load a LoRA adapter, so the adapter delta is merged into the bf16 weights and only the touched matrices are requantized to INT8 with the same converter that produced the served model; everything else is copied from the served file. Before any training, the converter was shown to reproduce the served layers byte for byte, which confirms that base and converter match.
- **Fault-tolerant training loop.** Checkpoints are written to a temporary location and swapped atomically, by default every 10 steps. The loop restarts from the last save on GPU faults only and stops on any other error. Before every long run, a preflight runs a syntax and lint check plus a data and loss-mask check, and a smoke run trains 6 steps, saves, resumes to step 8 and checks the adapter. Each run keeps its own copy of the trainer code, so later edits cannot change a run that is resuming.
- **What is kept.** Code is under version control. Weights and optimizer states of rejected runs are deleted; only metrics and reports are kept.

## 5. Timeline and what was learned

| Phase | Approximate time | What happened |
|---|---|---|
| Archive and first pipelines | late summer to early October 2026 | Importers, transcription, faces, hybrid search; insight generation over the archive |
| First training rounds | October 2026 | Three LoRA rounds on archive-derived data; none promoted because of regressions in personal answers and search; a frozen archive-use evaluation failed |
| Process-heavy preparation | October 2026 | A generation and review pipeline built around receipts, hashes and staged acceptance; little usable data per unit of effort |
| Pivot and questionnaire | late October to early November 2026 | Owner interview answers became the source of truth; old pipelines and intermediate datasets were deleted |
| Graph building | November 2026 | About thirty reading rounds over all sources, contradiction and episode passes, ~95% document coverage |
| Strategy review | mid-November 2026 | Core definition, graph as a pointer in search, dataset composition, evaluation design |
| Dataset preparation | late November 2026 | Core statements, D1, D2, frozen exam, replay selection, full audits |
| Canary | late November 2026 | 20 invented facts end to end through training, merge, INT8 and serving |
| Probe rounds | late November 2026 | Full D1 probes; error analysis |
| Pilot and v3 | late November 2026 | Focused runs on one life period (~270 facts) |
| v4 redesign | end of November to December 2026 | New data design from the v3 postmortem; results pending |

### Canary

Twenty invented facts were trained end to end. The base model answered 3 of 40 questions about them. An adapter trained on the facts alone answered 40 of 40 after INT8 conversion, but it collapsed general answers into a short persona style and lost a code answer. With the base model's own full-length answers to general prompts mixed in, it answered 39 of 40, kept its general style, and still called the search tool. Lesson: replay of the base model's own answers is necessary even for a tiny dataset.

### Probe rounds

The second probe trained on the full D1 (about 13,000 rows, about 16 million tokens, three passes in total).

- On the 130 recall questions of the closed-book exam, the score rose from about 0.19 to about 0.39: the model now knew things the base did not.
- Only about 3% of checked facts were firmly known (4–5 of 5 paraphrases right). Most were shaky.
- On general prompts it lost to the base about two to one, with answers half as long.
- It stopped calling search entirely.
- About a third of wrong statements were details carried over from a neighbouring fact, a quarter mixed two periods together, and the rest had no source in training at all.
- Questions anchored to a year were harder, and central facts held better than minor ones.
- False-premise questions were "corrected" with a substitute detail even when the model did not know the real one.

### Pilot and v3

To iterate faster, the next rounds trained on one life period only. The pilot used about 2,400 rows. v3 used about 3,800 rows built around a richer per-fact recipe from a literature review: fact cards, retellings, three hint levels, reverse questions, contrast pairs with neighbouring episodes, near-miss negatives and a large general replay share.

v3 did not improve recall: plain recall equalled the pilot within noise. It became much more agreeable to false details, accepting them in about 53% of cases against about 17% for the pilot, and "I don't remember" nearly disappeared. The postmortem found six causes, each listed in [Problems](#6-problems-symptoms-causes-and-fixes): negatives taught as substitutions, a replay share of about 70%, replay thinking that differed from personal thinking, leaking contrast pairs, training questions that gave the answer away, and unrelated tool-calling examples in replay that pushed real archive search calls down to a few percent of the mix.

### v4 redesign

v4 changes the data, not the hyperparameters:

- **Questions with fewer clues.** Each question carries one or two anchors from the fact and asks about what is not in the question. Word overlap with the fact is capped.
- **Thinking starts from memory.** Thinking must begin with what surfaces from memory, not with a restatement of the question, and may contain only details from the fact.
- **Negatives of the right kind.** For each fact, most negatives add a plausible false detail that the fact does not contain, and the answer says "I don't remember that" or "that didn't happen" without substituting anything. A smaller part swaps a detail the fact does contain and corrects it with the real one. Most false questions are paired with a minimally edited true twin that the model must confirm, and a few questions describe whole plausible events that never happened. A check drops false details that might actually be true.
- **Fewer contrast pairs.** At most one per fact, only with the closest neighbouring episode from the same period, and the answer names only the asked fact's distinguishing detail, never the neighbour's.
- **Search back in.** Real archive search calls and traces are restored to the mix.
- **Replay measured the way the loss sees it.** Replay is set to about 38% of the loss-bearing tokens. The first v4 build counted whole rows and ended up at about three quarters, so it was discarded before evaluation and rebuilt (see [Mix composition](#mix-composition-and-the-reasoning-behind-it)).

As of this writing the v4 data is prepared and the run and its evaluation are pending, so no results are claimed here.

### Tried and dropped

- **Early training rounds on archive-derived data.** None were promoted. Search regressions and invented claims had no single clear cause.
- **The base model as its own search teacher.** It did not research deeply even with a larger search budget: it kept searching on unanswerable questions, and its pass rate fell when the budget was raised. A stronger teacher replaced it after a comparison.
- **The first search-trace generator.** It saw only two of the main sources, about 40% of primary documents, could not see owner answers, ran with reasoning off, silently dropped long documents, and leaked 16 of 92 held-out facts through tool results. All its traces were discarded.
- **An early training mix built from facts in transcribed audio** rather than the questionnaire. It was superseded once the interview answers arrived.
- **A "memory mode" for the teacher without tools.** The teacher embellished about half of its answers. Instead, part of D1 is rendered with the tool schema present and answered from memory.
- **Returning extracted facts as search results.** This would teach the student to cite summaries and let the teacher find an answer key instead of researching.

## 6. Problems: symptoms, causes and fixes

Ordered from the most instructive.

| Symptom | Cause | Fix |
|---|---|---|
| The model accepted false details in about half of false-premise questions and almost never said "I don't remember" (v3) | Nearly all negatives had the form "no, not X but Y", so the model learned that a false premise is always corrected with a substitute and made one up for facts it did not know. (Fictional: asked "Did you sell your blue boat in spring?", it answers "No, the red one in autumn" without ever having learned about a boat.) | Most negatives now add a plausible false detail and the answer declines without substituting; most false questions have a true twin to confirm |
| The model stopped calling search (probe) | Thousands of rows showed the tool schema and answered from memory; only a few dozen contained a call | Calls where the knowledge map shows the fact is not learned, no call where it is; real search traces back in the mix |
| Recall stopped improving although the facts were all there (v3) | Replay grew to about 70% of the loss-bearing tokens, so the facts got a small share of each update | Measure replay share on loss-bearing tokens, not rows or whole-row tokens; v4 targets about 38% |
| Personal questions got a short paraphrase of the question instead of a recall step | Replay thinking was long and in a different language from the short personal thinking, so the model learned two unrelated behaviours | Thinking must start from memory; planned: replay with thinking in the same language and style as the personal data, checked on output |
| Wrong answers borrowed details from a neighbouring episode about twice as often as chance | Contrast pairs put two neighbouring episodes in one answer | At most one contrast pair per fact; the answer names only the asked fact's detail |
| Exam recall from a weak cue lagged training | Training questions repeated about twice as many words of the fact as exam questions, so the answer was half given | Word overlap between question and fact is capped |
| Exam scores were inflated | 11 of 15 composite exam pairs appeared together in training rows | The builder drops any row containing an exam pair or exam-like wording, not only exam facts |
| The search teacher "corrected" true premises | After a search that missed, it declared the premise false | Premise rejection only when a found document contradicts it |
| The same answers scored very differently between two judge runs | A single run of a small judge model varies by about ±0.07 | Median of 5 judge runs, paired comparisons on the same questions, group-level intervals |
| Probability of the key answer token rose but answers did not improve | Probing with a forced answer prefix is not the same as free generation | Used only as a cheap signal, never to stop training or accept a model |
| Forced-language transcription produced fluent text for clips in another language | The recognizer follows the forced language and outputs plausible words instead of failing | Forced language only on clips already known to be in that language; others stay on automatic detection |
| Facts and traces attributed statements to the wrong person | Multi-speaker audio without speaker separation; generic speaker labels read as names | Teacher told that speaker labels are unknown; strict speaker checks on facts |
| Training died repeatedly with an "illegal instruction" fault on one GPU, and a later code edit burned several retries | Most likely an aggressive clock setting on that card; the retry loop restarted on any error and picked up edited code | Lower clocks during training; atomic checkpoints; retry only on GPU faults; preflight and smoke run after every edit; frozen trainer copy per run |

## 7. Status

**Works:**

- Collection, transcription and hybrid search over the whole archive.
- A knowledge graph with owner answers, sources, links, episodes and marked contradictions.
- A core statement layer.
- A full train → merge → INT8 → serve route, checked byte for byte.
- A fault-tolerant training loop.
- An exam and knowledge map that measure memory, invention and false-premise handling separately.

**Does not work yet:**

- Firm recall. Trained adapters roughly double closed-book recall over the base, but only a small share of facts is held firmly.
- Saying "I don't remember". The fine-tuned models rarely do it, while the base model hedges often.
- Rejecting false premises without inventing a substitute.
- Keeping general skills and the habit of searching while gaining memory.
- An owner blind-comparison result. It has not been run, because no model has been promoted yet.

**Open questions:**

- How many facts a LoRA adapter on a model of this size can hold firmly.
- Whether reasoning over remembered facts produces conclusions the owner finds new and true.
- The right replay share and form: plain imitation of the base vs a distribution-matching loss.
- How to teach the choice between remembering and searching beyond supervised examples.
- Whether a separate adapter could later absorb new memories without erasing old ones.

## 8. What is not published and why

Nothing that touches the data is published: no archive, graph, core statements, training rows, exam questions, search traces, model outputs, adapters or merged weights. Even weights can reproduce training facts. Prompts, scripts and configuration are not published either, because they embed names, examples, paths and fragments of real data in ways that are hard to find reliably. The archive is very large, and no automated scan can guarantee that a release contains no personal information, so the method is published in prose only.

## 9. Lessons others could reuse

1. **Decide the source of truth first.** Interview answers from the person are worth more than thousands of extracted facts. Treat extracted facts as pointers to originals, not as answers.
2. **Define what belongs in the weights.** "Everything" fails. Gist of periods, people and decisions belongs in the weights; exact dates, quotes and counts belong in search.
3. **Canary first.** Run a handful of invented facts through the whole route, including merge, quantization and serving, before spending days on real training.
4. **Replay is mandatory, and its size matters.** Without it the adapter erases general skills and shortens answers; with too much, the personal facts get a small share of the update. Use the base model's own answers, in the same thinking style as the personal data.
5. **The form of the negatives sets the behaviour on unknown questions.** If false premises are always answered with a correction, the model invents corrections. Teach a plain "I don't remember" on plausible false details, and corrections only where the real detail is reliably known.
6. **Watch for shortcuts in your own questions.** If training questions contain most of the answer, recall from a weak cue is never trained. Compare word overlap in training and exam questions.
7. **Contrast examples can backfire.** Putting two similar episodes in one answer can teach the model to blend them.
8. **A tool schema without calls teaches the model not to call.** Count the rows that show the tool but never call it.
9. **Score three outcomes: right, wrong, abstained.** Accuracy alone rewards guessing. Report invention rate, false refusals and false-premise acceptance separately.
10. **Small judges are noisy.** Use several judge runs, paired comparisons on the same questions, and group-level intervals before believing a difference of a few points.
11. **Keep the exam out of the data at the level of wording and pairs, not just facts.** The facts themselves must be trained; only question wording and composite pairs must not leak.
12. **Make training restartable and preflighted.** Atomic checkpoints, retries only on hardware faults, a smoke run after every code change and a frozen copy of the trainer per run save more time than any hyperparameter.
13. **Simplicity beats process.** An early phase built around receipts, hashes and staged approvals produced little usable data. A plain graph under version control, one results log and one score per change moved faster.
