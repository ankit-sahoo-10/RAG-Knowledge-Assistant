"""Build the evaluation set from the corpus facts.

Each question has one source document (`doc_id`) and a short expected answer
string. Questions are worded differently from the documents on purpose, so
plain keyword overlap is not enough to find the source.

    python eval/make_questions.py --facts data/corpus/_facts.jsonl --out eval/questions.jsonl
"""

import argparse
import json
import random
from collections import Counter

PER_TYPE = {"runbook": 40, "incident": 35, "feature": 35, "policy": 20, "adr": 20}


def runbook_q(rng, f):
    options = [
        (f"Which port does {f['service']} listen on?", str(f["port"])),
        (f"Who owns {f['service']}?", f["team"]),
        (f"Where should I page someone if {f['service']} is broken?", f["channel"]),
        (f"What database backs {f['service']}?", f["datastore"]),
        (f"What is the p99 latency target for {f['service']}?", f"{f['slo_ms']} ms"),
        (f"When can we ship to production for {f['service']}?", f["deploy_window"]),
        (f"Which GCP region is {f['service']} deployed in?", f["region"]),
    ]
    return rng.choice(options)


def incident_q(rng, f):
    options = [
        (f"How long was the {f['incident']} outage?", f"{f['minutes']} minutes"),
        (f"What caused {f['incident']}?", f["cause"]),
        (f"Which service went down in {f['incident']}?", f["service"]),
        (f"What did customers notice during {f['incident']}?", f["impact"]),
        (f"Why did {f['service']} fail on {f['date']}?", f["cause"]),
    ]
    return rng.choice(options)


def feature_q(rng, f):
    options = [
        (f"Can customers on the {f['plans'][0]} tier use {f['feature']}?", f["plans"][0]),
        (f"What is the usage cap for {f['feature']}?", f"{f['limit']} {f['unit']}"),
        (f"Which feature flag controls {f['feature']}?", f["flag"]),
        (f"When was {f['feature']} released?", f["quarter"]),
        (f"Which team built {f['feature']}?", f["team"]),
    ]
    return rng.choice(options)


def policy_q(rng, f):
    city, topic = f["city"], f["topic"]
    wording = {
        "parental leave": f"How much parental leave do people in {city} get?",
        "home office equipment": f"What can {city} staff spend on home office gear?",
        "remote work": f"How many days a week can someone in {city} work from home?",
        "learning budget": f"What training budget do {city} employees have?",
        "public holidays": f"How many public holidays does the {city} office observe?",
        "travel per diem": f"What daily travel allowance applies to the {city} office?",
        "sick leave": f"How many sick days can {city} employees take without a note?",
        "relocation support": f"What relocation help is offered for moving to {city}?",
    }
    return wording[topic], f["value"]


def adr_q(rng, f):
    options = [
        (f"Why did we go with {f['chosen']} in {f['adr']}?", f["reason"]),
        (f"What did {f['adr']} decide to use for the {f['component']}?", f["chosen"]),
        (f"Which alternative was rejected in {f['adr']}?", f["other"]),
    ]
    return rng.choice(options)


MAKERS = {"runbook": runbook_q, "incident": incident_q, "feature": feature_q,
          "policy": policy_q, "adr": adr_q}


def ambiguous(doc, by_service_date):
    # "Why did X fail on DATE" must point at exactly one postmortem
    f = doc["facts"]
    return doc["type"] == "incident" and by_service_date[(f["service"], f["date"])] > 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--facts", default="data/corpus/_facts.jsonl")
    parser.add_argument("--out", default="eval/questions.jsonl")
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    docs = [json.loads(line) for line in open(args.facts)]
    by_service_date = Counter((d["facts"]["service"], d["facts"]["date"])
                              for d in docs if d["type"] == "incident")

    rows = []
    for kind, n in PER_TYPE.items():
        pool = [d for d in docs if d["type"] == kind and not ambiguous(d, by_service_date)]
        for doc in rng.sample(pool, n):
            question, answer = MAKERS[kind](rng, doc["facts"])
            rows.append({"id": f"q{len(rows) + 1:03d}", "type": kind, "question": question,
                         "answer": answer, "doc_id": doc["id"]})

    with open(args.out, "w") as out:
        for row in rows:
            out.write(json.dumps(row) + "\n")
    print(f"wrote {len(rows)} questions to {args.out}")


if __name__ == "__main__":
    main()
