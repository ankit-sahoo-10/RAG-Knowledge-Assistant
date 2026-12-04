"""Generate the synthetic knowledge base for a fictional company, Halden Systems.

The corpus mixes five kinds of internal documents: service runbooks, incident
postmortems, product feature pages, office policies and architecture decision
records. Every document carries a few specific facts (ports, owners, limits,
dates) so that evaluation questions have one correct source document.

Output is deterministic for a given seed:

    python data/generate_corpus.py --out data/corpus --count 5000
"""

import argparse
import json
import random
from pathlib import Path

PREFIXES = [
    "ledger", "billing", "auth", "search", "catalog", "invoice", "payout", "notify",
    "profile", "session", "ingest", "export", "report", "audit", "pricing", "quota",
    "media", "thumbnail", "geo", "routing", "inventory", "checkout", "cart", "loyalty",
    "fraud", "kyc", "webhook", "scheduler", "metrics", "tracing", "config", "feature",
    "identity", "consent", "email", "sms", "push", "ledgerx", "settle", "refund",
]
SUFFIXES = [
    "api", "worker", "sync", "gateway", "store", "indexer", "router", "cache",
    "scheduler", "bridge", "exporter", "collector", "proxy", "relay", "service",
]
TEAMS = [
    "Payments Core", "Identity", "Search Platform", "Data Infrastructure", "Growth",
    "Notifications", "Risk", "Developer Experience", "Storage", "Observability",
    "Merchant Tools", "Mobile Platform", "Billing Ops", "Compliance Engineering",
]
DATASTORES = ["PostgreSQL", "Redis", "Cassandra", "BigQuery", "Elasticsearch", "MySQL", "Spanner", "S3"]
REGIONS = ["europe-west1", "us-central1", "us-east4", "asia-south1", "europe-north1"]
WINDOWS = ["Tuesday 10:00-12:00 UTC", "Wednesday 14:00-16:00 UTC", "Thursday 09:00-11:00 UTC",
           "Monday 15:00-17:00 UTC", "any weekday before 16:00 UTC"]
ROLES = ["engineering manager", "staff engineer", "team lead", "duty SRE", "product owner"]

ROOT_CAUSES = [
    ("an expired TLS certificate on the internal load balancer", "certificate expiry is now monitored 30 days ahead"),
    ("a connection pool limit of 20 that was exhausted under peak traffic", "the pool was raised and made configurable"),
    ("a schema migration that locked a hot table", "migrations now run with lock timeouts"),
    ("a bad feature flag rollout to 100% of traffic", "flags must ramp through 1%, 10% and 50% first"),
    ("a DNS change that pointed clients at a decommissioned host", "DNS changes need a second reviewer"),
    ("a memory leak in the JSON serializer after a library upgrade", "the library was pinned and a soak test added"),
    ("disk exhaustion from unrotated debug logs", "log rotation is enforced by the base image"),
    ("a retry storm from clients without backoff", "the SDK now uses jittered exponential backoff"),
    ("clock skew between nodes breaking token validation", "NTP drift alerts were added"),
    ("a cache stampede after a full cache flush", "cache warmup runs before traffic is shifted"),
    ("an upstream provider rate limit that was silently lowered", "provider limits are now checked daily"),
    ("a misconfigured autoscaler minimum of zero replicas", "minimum replicas is validated in CI"),
]
IMPACTS = ["checkout failures for some EU customers", "delayed notifications", "slow search results",
           "failed logins on mobile", "duplicate invoice emails", "missing dashboard data",
           "stuck payouts", "webhook delivery delays", "errors in the public API"]

FEATURE_WORDS_A = ["Smart", "Bulk", "Instant", "Scheduled", "Shared", "Custom", "Advanced", "Auto",
                   "Unified", "Secure", "Live", "Batch", "Guided", "Multi", "Offline"]
FEATURE_WORDS_B = ["Routing", "Exports", "Payouts", "Reports", "Workspaces", "Alerts", "Invoices",
                   "Refunds", "Tagging", "Webhooks", "Approvals", "Audit Trail", "Forecasts",
                   "Reconciliation", "Dashboards", "Templates", "Segments", "Roles"]
PLANS = [["Enterprise"], ["Team", "Enterprise"], ["Free", "Team", "Enterprise"], ["Team"]]
LIMIT_UNITS = ["requests per minute", "rules per workspace", "exports per day", "members per workspace",
               "webhooks per account", "saved views per user", "API keys per project"]
QUARTERS = [f"Q{q} {y}" for y in (2023, 2024, 2025, 2026) for q in (1, 2, 3, 4)]

CITIES = ["Lisbon", "Berlin", "Bangalore", "Toronto", "Austin", "Dublin", "Singapore", "Warsaw",
          "Sao Paulo", "Nairobi", "Melbourne", "Tokyo", "Madrid", "Amsterdam", "Seoul", "Zurich",
          "Krakow", "Pune", "Denver", "Lagos"]
POLICY_TOPICS = ["parental leave", "home office equipment", "remote work", "learning budget",
                 "public holidays", "travel per diem", "sick leave", "relocation support"]

TECH_CHOICES = [("Kafka", "RabbitMQ"), ("PostgreSQL", "MongoDB"), ("gRPC", "REST"), ("Redis", "Memcached"),
                ("Terraform", "Pulumi"), ("Go", "Java"), ("ClickHouse", "Druid"), ("Envoy", "NGINX"),
                ("Temporal", "Airflow"), ("OpenTelemetry", "Zipkin"), ("Bazel", "Gradle"), ("Vault", "SOPS")]
REASONS = ["lower operational overhead for a small team", "better ordering guarantees per key",
           "existing in-house expertise", "cheaper at our expected volume", "first-class support on GCP",
           "simpler local development", "stronger consistency for financial records",
           "faster cold starts", "mature client libraries in all our languages"]
COMPONENTS = ["event bus", "order ledger", "internal RPC", "rate limiter state", "infrastructure code",
              "batch pipeline", "analytics store", "edge proxy", "workflow engine", "tracing backend",
              "build system", "secret storage"]

FILLER = [
    "This page is maintained by the owning team and reviewed every quarter.",
    "If something here is out of date, open a ticket in the team's queue rather than editing in place.",
    "Related dashboards are linked from the service catalog.",
    "All times are in UTC unless stated otherwise.",
    "Changes to this document follow the usual review process.",
    "For general questions, use the #ask-platform channel before paging anyone.",
    "Historical versions of this page are kept in the wiki history.",
    "Staging mirrors production configuration except for data retention.",
    "Access to production requires a just-in-time grant from the access portal.",
    "Runbooks are expected to be readable by an engineer who has never seen the service.",
]


def pick(rng, items, k):
    return rng.sample(items, k)


def filler(rng, n=2):
    return " ".join(pick(rng, FILLER, n))


def service_names():
    return [f"{p}-{s}" for p in PREFIXES for s in SUFFIXES]


def runbook(rng, name):
    team = rng.choice(TEAMS)
    port = rng.randrange(7000, 9900)
    store = rng.choice(DATASTORES)
    slo = rng.choice([100, 150, 200, 250, 300, 400, 500, 800])
    region = rng.choice(REGIONS)
    window = rng.choice(WINDOWS)
    role = rng.choice(ROLES)
    channel = f"#oncall-{team.lower().replace(' ', '-')}"
    facts = {"service": name, "team": team, "port": port, "datastore": store, "slo_ms": slo,
             "region": region, "deploy_window": window, "escalation": role, "channel": channel}
    body = f"""# Runbook: {name}

{name} is owned by the {team} team. Pages go to {channel}; if nobody acknowledges within 15 minutes,
escalate to the team's {role}.

## Overview

The service exposes its HTTP API on port {port} and stores its state in {store}. It runs in
{region} with at least three replicas. {filler(rng)}

## Service level objective

The p99 latency target is {slo} ms, measured at the load balancer over a rolling 30-day window.

## Deploys

Production deploys for {name} happen in the {window} window. Hotfixes outside the window need
approval from the {role}.

## Common alerts

- High error rate: check recent deploys first, then the {store} health dashboard.
- Latency above {slo} ms: look for noisy neighbours and slow queries.

{filler(rng)}
"""
    return f"Runbook: {name}", body, facts


def incident(rng, num, services):
    svc = rng.choice(services)
    cause, fix = rng.choice(ROOT_CAUSES)
    minutes = rng.randrange(7, 300)
    year = rng.choice([2024, 2025, 2026])
    date = f"{year}-{rng.randrange(1, 13):02d}-{rng.randrange(1, 29):02d}"
    impact = rng.choice(IMPACTS)
    inc_id = f"INC-{num}"
    facts = {"incident": inc_id, "service": svc, "cause": cause, "fix": fix, "minutes": minutes,
             "date": date, "impact": impact}
    body = f"""# Postmortem {inc_id}: {svc} outage on {date}

## Summary

On {date}, {svc} was degraded for {minutes} minutes, causing {impact}.

## Root cause

The outage was caused by {cause}.

## Remediation

As a follow-up, {fix}. The action items are tracked in the incident ticket.

## Timeline

Detection came from automated alerts. The incident commander declared recovery after error rates
returned to baseline. {filler(rng)}
"""
    return f"Postmortem {inc_id}", body, facts


def feature(rng, name):
    plans = rng.choice(PLANS)
    limit = rng.choice([5, 10, 20, 25, 50, 100, 200, 500, 1000])
    unit = rng.choice(LIMIT_UNITS)
    flag = "ff_" + name.lower().replace(" ", "_")
    quarter = rng.choice(QUARTERS)
    team = rng.choice(TEAMS)
    facts = {"feature": name, "plans": plans, "limit": limit, "unit": unit, "flag": flag,
             "quarter": quarter, "team": team}
    body = f"""# Feature: {name}

{name} launched in {quarter} and is built by the {team} team.

## Availability

{name} is available on the {", ".join(plans)} plan{"s" if len(plans) > 1 else ""}. Accounts on other
plans see an upgrade prompt.

## Limits

Each account can use up to {limit} {unit} with {name}. Higher limits need a support request.

## Rollout

The feature is gated behind the flag `{flag}`. {filler(rng)}
"""
    return f"Feature: {name}", body, facts


def policy(rng, city, topic):
    if topic == "parental leave":
        value = f"{rng.choice([12, 16, 18, 20, 24, 26])} weeks of fully paid leave"
    elif topic == "home office equipment":
        value = f"a one-time budget of {rng.choice([500, 750, 1000, 1200, 1500])} EUR"
    elif topic == "remote work":
        value = f"up to {rng.choice([2, 3, 4])} remote days per week"
    elif topic == "learning budget":
        value = f"{rng.choice([800, 1000, 1500, 2000, 2500])} EUR per year for courses and conferences"
    elif topic == "public holidays":
        value = f"{rng.choice([9, 10, 11, 12, 13, 14])} paid public holidays per year"
    elif topic == "travel per diem":
        value = f"a daily allowance of {rng.choice([45, 55, 60, 70, 80, 95])} EUR"
    elif topic == "sick leave":
        value = f"{rng.choice([10, 12, 15, 20])} paid sick days per year without a doctor's note"
    else:
        value = f"a relocation package of {rng.choice([3000, 5000, 7500, 10000])} EUR"
    facts = {"city": city, "topic": topic, "value": value}
    body = f"""# {city} office: {topic} policy

Employees based in the {city} office are entitled to {value}.

## Details

This policy applies to permanent employees after their probation period. Contractors follow the
terms of their agreement. Questions go to People Operations. {filler(rng)}
"""
    return f"{city} office: {topic} policy", body, facts


def adr(rng, num):
    chosen, other = rng.choice(TECH_CHOICES)
    component = rng.choice(COMPONENTS)
    reason = rng.choice(REASONS)
    year = rng.choice([2022, 2023, 2024, 2025])
    adr_id = f"ADR-{num:04d}"
    facts = {"adr": adr_id, "chosen": chosen, "other": other, "component": component,
             "reason": reason, "year": year}
    body = f"""# {adr_id}: {chosen} for the {component}

Status: accepted ({year})

## Context

We needed a technology for the {component}. The candidates were {chosen} and {other}.

## Decision

We use {chosen} for the {component}. The main reason is {reason}.

## Consequences

{other} is no longer supported for new work on the {component}. {filler(rng)}
"""
    return f"{adr_id}: {chosen} for the {component}", body, facts


def generate(count, seed=7):
    rng = random.Random(seed)
    services = service_names()
    rng.shuffle(services)
    features = [f"{a} {b}" for a in FEATURE_WORDS_A for b in FEATURE_WORDS_B]
    rng.shuffle(features)
    policies = [(c, t) for c in CITIES for t in POLICY_TOPICS]

    # share of each document type
    plan = [("runbook", 0.30), ("incident", 0.30), ("feature", 0.25), ("policy", 0.03), ("adr", 0.12)]
    sizes = {kind: int(count * share) for kind, share in plan}
    sizes["incident"] += count - sum(sizes.values())
    sizes["runbook"] = min(sizes["runbook"], len(services))
    sizes["feature"] = min(sizes["feature"], len(features))
    sizes["policy"] = min(sizes["policy"], len(policies))
    sizes["incident"] += count - sum(sizes.values())

    docs = []
    for name in services[: sizes["runbook"]]:
        docs.append(("runbook",) + runbook(rng, name))
    owned = services[: sizes["runbook"]]
    for i in range(sizes["incident"]):
        docs.append(("incident",) + incident(rng, 2000 + i, owned))
    for name in features[: sizes["feature"]]:
        docs.append(("feature",) + feature(rng, name))
    for city, topic in policies[: sizes["policy"]]:
        docs.append(("policy",) + policy(rng, city, topic))
    for i in range(sizes["adr"]):
        docs.append(("adr",) + adr(rng, i + 1))

    for i, (kind, title, body, facts) in enumerate(docs):
        yield {"id": f"doc-{i:05d}", "type": kind, "title": title, "text": body, "facts": facts}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/corpus")
    parser.add_argument("--count", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(out / "_facts.jsonl", "w") as facts_file:
        for doc in generate(args.count, args.seed):
            (out / f"{doc['id']}.md").write_text(doc["text"])
            facts_file.write(json.dumps({"id": doc["id"], "type": doc["type"], "title": doc["title"],
                                         "facts": doc["facts"]}) + "\n")
            n += 1
    print(f"wrote {n} documents to {out}")


if __name__ == "__main__":
    main()
