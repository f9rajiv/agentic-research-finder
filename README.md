# Multi-Agent System for Research Opportunity Discovery and Eligibility Checking

A multiagent system that helps a student find research internships and researchers to work with, and checks eligiblity based on country.

## What it does

You give about yourself in normal words. About what you study, what you are interested in, where you are from, where you live and where you want to go.

It then does four things for you.

1. **Finds** research programmes (internships, summer schools) and researchers who work on your topic.
2. **Checks** whether you are allowed to apply and work there, using official rules, and shows the official page it used.
3. **Compares** each result with your background and says whether the fit is strong, partial or weak.
4. **Ranks** everything and tells you what to do next, with a step-by-step plan for the best three.

After that you can ask short follow-up questions, such as "explain number 2".

## What an answer looks like

Here is a part of output. It was written for a German master's student in physics who asked for particle physics internships in Germany.

```
PROGRAMMES, BEST FIRST (1)

1. DESY Summer Student Programme
DESY (Deutsches Elektronen-Synchrotron), Germany
Eligibility: eligible | Fit: strong | Status: open
Deadline: 2027-01-31 (confirmed, 2027 round), 45 days left
Next: Apply by 2027-01-31 (45 days left).
Link: https://summerstudents.desy.de/
Last checked: 2026-12-15
```

Below the short list, the report explains the top results. It says why you are eligible, which official source, what matches your profile, what is missing and what need quick attention, and it gives a plan.

A full example run is saved in `demo/quick_demo.txt`.

## What you need

- Python 3.12
- Access to a model server that speaks the OpenAI API. That means an address, a key, and a chat model that can call tools.

The system was built and tested on Lehmus AI, the model server of the University of Oulu, with the chat model Qwen3.8 27B. Lehmus needs the university network or its VPN. Nothing in the code is tied to Lehmus, so another server or a stronger model should work the same way, but that was not tried.

## Set it up

Run these in the project folder.

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.format .env
```

On Windows, the second line is `.venv\Scripts\activate` and the last one is `copy .env.format .env`.

Now open `.env` and fill in these three lines.

| Line | What to put there |
|---|---|
| `MODEL_API_BASE` | The address of the model server, which usually ends in `/v1` |
| `MODEL_API_KEY` | Your key for that server |
| `CHAT_MODEL` | The name of the chat model on that server |

That is all the system needs. Never share your `.env` file. It is already kept out of git.

## Check that it works

```
python server_test.py
```

This sends one small request to each model and makes one tool call. You should see `success` next to the chat model and next to "ADK tool call via chat_completions". The last line ("via responses") may say `no`. That is fine, because the system does not use it.

## Run it

To use it in the terminal, run this.

```
adk run research_discovery
```

To use it in the browser, run this instead. Then open the address it prints and choose `research_discovery` from the list.

```
adk web
```

Both use the same agents and give the same answers.

## What to type

Start by describing yourself and what you want. Here is an example.

> I am a master's student in astronomy at the University of Oulu. I am from Nepal and I live in Finland on a student residence permit. I am interested in radio astronomy and pulsars, and I know Python. Find research internships for me in Finland, Germany or the Netherlands.

A full search usually takes three to four minutes. When the model server is busy it can take up to eight. The terminal prints a `[started]` line when your message arrives, and one line each time an agent finishes.

One search checks the best 3 programmes and 3 researchers in full. Other good matches are listed by name under the report, and you can ask for any of them by its number.

Then you can ask follow-ups. These are fast, because they use what was already found.

| You type | What happens |
|---|---|
| `explain number 2` | The full explanation for result 2 |
| `tell me more about R1` | Details about researcher R1 |
| `recheck number 1` | Reads the official page again and says whether the dates still hold |
| `read the official rules for Germany` | Reads Germany's official immigration page for you |

If you forgot to say your field, it asks. If you do not say where you live, it assumes a country from your university or from what you wrote, tells you so, and you can correct it. If something in your profile is wrong, just say so and it checks the results again.

## Optional extras

These lines in `.env` are optional. If one is empty, that feature is simply off. Nothing breaks. The three model lines each take the name of a model on the same server.

| Line | What it adds |
|---|---|
| `EMBEDDING_MODEL` | The programme search. Without it, you only get researchers, and the report tells you so |
| `RERANKER_MODEL` | Better ordering of results |
| `GUARDRAIL_MODEL` | A safety check on every message before the agents see it |
| `OPENALEX_API_KEY` | Your own daily limit for the researcher search |

## How it works

An "agent" here is an AI model with one clear job and its own tools. There are seven of them. A supervisor decides which ones a request needs.

```
your message
  -> Safety check      stops harmful or manipulative messages (when switched on)
  -> Intake            notes what you said about yourself
  -> Supervisor        decides what to do
       -> a full search
            1. Discovery        finds programmes and researchers
            2. Analysis         describes each result
            3. Eligibility      can you apply?      \  these two run
            4. Research Fit     does it suit you?   /  at the same time
            5. Strategy         ranks and plans
       -> or just one of them, for a small request
       -> or an answer from what is already stored
  -> Final check       removes any link that is not in the stored data, and adds
                       a missing date label or legal note
```

 The system avoids self made up programmes, dates and links because  all the names, links, dates, labels and the report itself are produced by ordinary code from stored data and the AI model explains and compares. 

## Where the information comes from

| Source | What it holds |
|---|---|
| `research_discovery/data/opportunities.json` | 95 real programmes from 26 European countries, each with its official link and the day it was last checked |
| `research_discovery/data/eligibility_rules.json` | Rules read from official immigration pages for Finland, Germany and the Netherlands, plus the official immigration link for 32 European countries |
| OpenAlex (openalex.org) | An open catalogue of researchers and their publications, searched live |
| Official web pages | Read only when you ask for a recheck or for a country's rules |

Your nationality and permit are sent only to the model server. OpenAlex only receives topic words, countries and the name of your university.

## What it does not do

- It does not give legal advice. Eligibility answers are general information. Always check the official page before you apply.
- It does not invent anything. If something is unknown it says "unknown", "none advertised" or "not verified".
- It does not apply or send emails for you.
- Programmes are from Europe and mostly from science and technology. Verified rules cover Finland, Germany and the Netherlands. For other countries it gives you the official link and says the result is not verified.
- Stored dates can get old. Every result shows when it was last checked, and you can ask for a recheck.
- It does not remember you between conversations.

## What is in the folder

```
research_discovery/
  agent.py          the supervisor and how the agents are connected
  agents/           one file per agent, plus the safety checks
  tools/            the functions the agents can call
  rag/              the programme search (embeddings and reranking)
  data/             the programmes, the eligibility rules, country codes
  config.py         reads .env
scripts/
  quick_demo.py               sends one message through the whole system
  refresh_opportunities.py    re-reads every official link and reports changes
tests/              checks for every tool and every agent
demo/               a saved example run
server_test.py      quick check that the model server answers
requirements.txt    the packages to install
.env.format         template for your .env file
```

## Try the examples and the checks

Run one example. It sends one message through the whole system, prints the report and saves the run in `demo/quick_demo.txt`.

```
python -m scripts.quick_demo
```

The same, with your own message.

```
python -m scripts.quick_demo --message "I am a bachelor student in physics in Finland. Find summer research programmes for me in Germany."
```

Each file in `tests/` is run on its own. Here are two of them.

```
python -m tests.test_shortlist
```

```
python -m tests.test_supervisor
```

The first test  example is quick and needs no model. The second test example runs whole conversations against the real system and takes several minutes.
