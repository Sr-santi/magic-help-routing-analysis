# Challenge 4

Find where users of Magic Help, a support agent for a low-code platform, leave the intended conversation flow, using NER, topic models (BERTopic, with LDA as the comparison) and the node path of each conversation.

## Task

From *NLP Avanzado: Reto IV* (Bourbaki). 2 hours, not graded.

1. Extract findings from the conversation text with NER and LDA.
2. Find patterns that separate conversations that ended from those that continued.
3. Give actionable recommendations for the agent's routing.

## Flow

As documented in the PDF (page 3): [`docs/prompt_flow.svg`](docs/prompt_flow.svg).

As the data shows it, counted from the `path` field: [`docs/observed_flow.svg`](docs/observed_flow.svg). Two differences from the PDF:

- A node `magic_help_skill_eval` sits between the guide and the router. It waits for the user's message.
- The error node (`magic_help_skill_error`, the PDF's `SYNTAX_ERROR`) is reached from six nodes, not drawn as one isolated box.

Render: `d2 docs/<name>.d2 docs/<name>.svg` (layout and sketch style are pinned in each file).

## Data

`data/magic_data_raw.csv`, 88 MB. A symlink to the file in the parent folder; `data/` is gitignored.

15,797 conversations, one row each, no missing values, no duplicate IDs. Last update 2025-09-08 to 2025-12-03. One skill version (`55`). 4,030 users (`identity` in `CONVERSATION`), median 2 conversations each, max 165.

The PDF lists 7 columns. The file has 8: `CONVERSATION` is a JSON with the agent's state, including `path`, the full node sequence. That gives the routing without any NLP.

| Where it stopped (`LAST_NODE_ID`) | `NEXT_NODE_ID` | Conversations | Share |
|---|---|---:|---:|
| `magic_help_guide`, waiting for the user | `magic_help_skill_eval` | 13,822 | 87.5% |
| `magic_help_skill_error` | `__finish__` | 1,820 | 11.5% |
| `feedback` | `magic_help_skill_eval` | 95 | 0.6% |
| `goodbye_magic_help` | `__finish__` | 55 | 0.3% |
| `magic_help_skill_eval`, still processing | `user_inquiry_classifier` and others | 5 | 0.0% |

So "ended" (`__finish__`, 1,875) is 97% crashes. Only 55 users said goodbye; the rest of the "continued" conversations are users who stopped replying.

Messages: 79,370. 46,671 from the assistant, 32,699 from users.

| User messages in the conversation | Conversations |
|---:|---:|
| 0 | 6,180 |
| 1 | 4,033 |
| 2 | 1,807 |
| 3 or more | 3,777 |

- 6,180 conversations (39%) have no user message. 5,949 got the greeting and no reply; 231 crashed in `user_data` before the greeting.
- Every error conversation that has messages ends on a user message (1,589 of 1,589): the agent crashed while answering it.
- Errors by the node before them: `magic_help_rag` 845, `user_inquiry_classifier` 397, `magic_help_guide` 325, `user_data` 228, `magic_help_skill_eval` 19, others 6.
- The router made 32,428 decisions: 16,412 need info (50.6%), 15,219 ambiguous or chat (46.9%), 397 error, 344 not satisfied, 56 quit.
- Language of user messages, read from the user's own words (code stripped; Spanish/Portuguese function words first, then lingua; 96% agreement with Jev on 600 messages): 65% Spanish, 18% Portuguese, 7% English, 10% too short to tell. Greetings are 11,702 Spanish and 3,863 Portuguese. The data is anonymised (`Oz_land`, `Verdiflow`, fake URLs), but first names stay in the greetings.
- User messages: median 69 characters. 4,537 are 20 or less ("si", "hola", "quero"). 1,671 are over 2,000, up to 1.37 M: pasted code, JSON and error logs. 12.9% have 3 words or fewer; 12.2% look like code or logs.
- `CONV_SECONDS`: median 23 s, max 5.5 M s (64 days). Use the median, not the mean.

## Notebook

[`magic_help_analysis.ipynb`](magic_help_analysis.ipynb), executed, with every output. It opens with the results at a glance; each section starts with its question and answer. Plan: [`docs/solution_plan.svg`](docs/solution_plan.svg). Why the topic model changed: [`docs/topic_models.svg`](docs/topic_models.svg). Visual report: [`docs/report.html`](docs/report.html) (open in a browser). Cheap steps run on every row; the paid models see only samples.

| Step | Input | Tool |
|---|---|---|
| 1. Parse JSON and `path`, label outcomes | 15,797 conversations | pandas |
| 2. Routing metrics: where conversations stop, crash rate per node, turns | 15,797 conversations | pandas |
| 3. One row per user message, with the router's decision for it | 32,699 messages | pandas |
| 4. Message flags (regex, defined below): code or log, error text, acks, language (code stripped, es/pt function words first, lingua otherwise) | 32,699 messages | regex, lingua |
| 5. Cap at 1,000 characters, strip code (topics only), drop acks, dedupe | 27,428 unique messages, 6.1 M characters (from 24.9 M) | pandas |
| 6. Language check: Jev says which language 600 random messages are in; each language rule is scored against it | 600 messages | Jev |
| 6a. Intent and entities from 3 chat models; their 2-of-3 vote is the silver label | 219 last messages, by outcome, at least 40 per language | OpenRouter |
| 6b. NER strategies A-D scored against silver, overall and per language | 27,428 messages (GLiNER: 1,219) | spaCy es/pt/en, regex, GLiNER |
| 6c. Router audit and frustration | 2,650 last messages | Jev |
| 7. Topics: BERTopic on multilingual embeddings, long messages in 120-token pieces (6 values of k x 3 seeds), LDA as the comparison (2 units x 6 k x 3 seeds), then topic names from the 3 chat models | 27,405 messages / 9,309 conversations | sentence-transformers, BERTopic, scikit-learn, OpenRouter |
| 8a. Ended (crashed) vs continued, per conversation: logistic regression, 5 folds grouped by user | 9,612 conversations | scikit-learn |
| 8b. Silent after an answer, per message: same model | answered messages, no crash | scikit-learn |
| 9. Read 10 conversations by hand | 10 conversations | reading |
| Results: ledger (rows, seconds, calls, US$ per step), scorecards, findings | | |

There are no human labels yet. The notebook writes `data/gold_to_label.csv` (219 rows, with language and silver filled in). Correct it, save it as `data/gold_labels.csv`, and every score recomputes against it.

### The two regex sets

"Rules" used to mean two different things. They now have separate names.

**Message flags** (step 4), on every user message. Section 8 uses them as the "+ message flags" features.

| flag | true when | share |
|---|---|---:|
| `is_code` | the first 5,000 characters hold a ```` ``` ```` fence, `Traceback`, a JSON key, a line starting with `def`/`import`/`from`/`const`/`function`/`SELECT`, `=>` or a closing tag; or over 12% of them are symbols | 11.7% |
| `has_error_text` | `*_error`, `bad_request`, `invalid_routing`, `httpError`, `Traceback`, `syntax error`, `Error building compiled_code`, or a 4xx/5xx code followed by "error", "bad request" or "internal" | 7.6% |
| `is_ack` | 3 words or fewer | 12.8% |
| `lang` | code stripped; under 3 words left is `other`; Spanish or Portuguese function words decide first; lingua (es/pt/en) otherwise | es 65% |

**NER patterns** (strategy B, function `ner_patterns`), one per entity type:

| type | matches | F1 |
|---|---|---:|
| `TOOL` | one of 58 hand-picked names as a whole word (Magic Flow, Verdiflow, MCP, GPT, Python, SQL, Jira, n8n, …; `TOOLS` in the notebook) | 0.70 |
| `NODE` | a `snake_case` or `UPPER_SNAKE` word that is not already an error (`mr_case_init`) | 0.64 |
| `ERROR` | the error-text regex above, without `Traceback` | 0.56 |

### Outcome labels

| Label | Rule | Conversations |
|---|---|---:|
| `bounced` | no user message, not an error | 5,949 |
| `abandoned` | 1 or more user messages, waiting at the guide | 7,873 |
| `error` | `LAST_NODE_ID = magic_help_skill_error` | 1,820 |
| `goodbye` | `LAST_NODE_ID = goodbye_magic_help` | 55 |
| `feedback` | `LAST_NODE_ID = feedback` | 95 |
| `processing` | stopped mid-turn | 5 |

Ended (`NEXT_NODE_ID = __finish__`) is `error` + `goodbye`. Per message, `continued` means the user wrote again.

### Metrics and how the pick was made

| Area | Metrics | Rule | Pick |
|---|---|---|---|
| Language | agreement with Jev on 600 messages | highest agreement | es/pt function words first, then lingua (96%; the first version 80%) |
| NER | F1 per type and per language against silver (bootstrap interval), coverage, seconds and US$ per 1,000 messages | best local F1; within 0.05, the cheaper one | B, regex patterns (F1 0.65; es 0.65, pt 0.68, en 0.64) |
| Topics | language NMI (does the topic follow the language), diversity, silhouette gap over shuffled embeddings (BERTopic), stability across 3 seeds (LDA), held-out NPMI (reported only: it favours one-language topics) | BERTopic: language NMI <= 0.1, diversity >= 0.7, silhouette gap >= 0.1, then the largest gap. LDA: diversity >= 0.7, stability >= 0.6, language NMI <= 0.1, then best NPMI | BERTopic, k=10 (gap 0.18, language NMI 0.02). LDA passes no config: conversation, k=8, language NMI 0.20, stability 0.34 |
| Topic names | held-out accuracy when each model picks from its own names | | 38-53% (chance 10%) |
| Router audit | kappa between router and Jev; accuracy against silver | | router 47%, Jev 95%, kappa 0.14 |
| Ended vs continued | ROC-AUC and PR-AUC, grouped 5-fold | | 0.68 routing, 0.71 + message flags, 0.73 + NER and topics |
| Silent after an answer | ROC-AUC and PR-AUC, grouped 5-fold | | 0.65 routing, 0.65 + message flags, 0.66 + NER and topic (PR-AUC 0.39 vs 0.26 base) |

## Results

- **Users leave by going silent.** 38% never answer the greeting and 50% stop after one or more messages. 0.3% say goodbye. Ended almost always means crashed: 1,820 of 1,875.
- **Crashes cluster after documentation search.** 46% of crashes come right after `magic_help_rag`, 5.1% of its visits. The last message before a crash is code twice as often as before abandonment (19% vs 9%).
- **The router sends 47% of messages back to the guide as `chat`.** Jev reads 85% of those as questions. On 219 silver-labelled messages the router agrees with the labels 47% of the time and Jev 95%.
- **Users rarely say they are frustrated before leaving.** Jev finds frustration in 0.4% of last messages before a crash or abandonment.
- **Domain regex patterns beat generic NER, in every language.** F1 0.65 for the patterns (0.64-0.68 per language) against 0.12 for spaCy. The most common errors: `400 compiled_code`, `httpError`, `inputs_not_found_in_context_error`.
- **Language was measured wrong at first, and the first topics followed it.** Stopwords on raw text agreed with Jev 80% of the time; on the user's own words, 96%. LDA with one vocabulary for three languages still learns the language (language NMI 0.20); BERTopic on multilingual embeddings does not (0.02).
- **Topics separate risky requests.** API and node configuration end 23-30% of the time, sales and finance questions 7%, against 17% on average.
- **Going quiet after an answer is hard to predict from the text** (ROC-AUC 0.66): users leave early, and the words say little about who.
- **Cost:** US$0.52 for 4,057 paid calls in this run, about 19 minutes in all.

Recommendations, in order:

1. Guard documentation search against pasted code and logs, and let the guide answer when it fails.
2. Run Jev beside the router in shadow mode, then let it route.
3. Add an error-help branch for the common error codes.
4. Ask whether an answer helped, and test a shorter greeting.
5. Hand-label the gold sample.

Details are at the end of the notebook.

## Setup

```bash
uv sync
ln -s ../../magic_data_raw.csv data/magic_data_raw.csv   # if the link is missing
uv run jupyter nbconvert --to notebook --execute --inplace magic_help_analysis.ipynb
```

The first run downloads GLiNER (about 1 GB), the multilingual sentence model `paraphrase-multilingual-MiniLM-L12-v2` (about 470 MB) and the NLTK stopwords, and calls OpenRouter (about US$0.52). Later runs read `data/cache/`.

### Models and cost

All through OpenRouter, chosen for price. Prices from OpenRouter's model list, per 1 M tokens in / out, read 2026-12-03.

| Model | Kind | Price | Use |
|---|---|---|---|
| `~typesafe/jev-latest` (answered as `jev-1.14-20261014`) | closed, decisions only, `/api/alpha/decisions` | US$0.0000148 per call, measured on one 353-token call | intent and frustration on 2,650 last messages: US$0.067; language of 600 messages: US$0.010 |
| `typesafe/jev-router` | closed router, `/chat/completions` | depends on the model it picks; a test call went to `z-ai/glm-5.4` (US$1.40 / US$4.40) | gold sample only; log `usage.cost` and `model` per call |
| `deepseek/deepseek-v4.1-flash-1017` | open weights | US$0.020 / US$0.200 | gold sample |
| `google/gemini-3.1-flash-lite` | closed | US$0.250 / US$1.500 | gold sample |

Challenge 2's `google/gemini-3.8-flash` costs US$0.825 / US$4.125, so it is left out.

A Jev decisions request (the setup tests used made-up text like this; the notebook sends user messages from the dataset):

```json
{"model": "~typesafe/jev-latest",
 "state": "User: how do I add a print to debug my node input?",
 "questions": {"intent": {"type": "choice", "criteria": {
   "need_info": "asks for docs or code", "chat": "greeting or small talk",
   "not_satisfied": "complains about an answer", "quit": "wants to leave"}}}}
```

It answered `need_info` with probability 1. Question types: `choice`, `score`, `box`, `noul`.

For the LLM steps, put the OpenRouter key in `challenge_4/.env`:

```bash
OPENROUTER_API_KEY=your-key
```
