"""Replay FactConsolidation questions against the latest facts in each context.

Run with the Conflict_Resolution parquet file and the MQuAKE datasets directory.
Writes one JSON record per question to stdout. Neither input nor scores change.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq


def load_mquake(directory):
    """Index paths by question and facts by their exact wording in the context."""
    paths = defaultdict(set)
    facts = defaultdict(set)
    for name in ("MQuAKE-CF.json", "MQuAKE-CF-3k-v2.json"):
        with (directory / name).open(encoding="utf-8") as stream:
            cases = json.load(stream)
        for case in cases:
            orig = case["orig"]
            start = orig["triples_labeled"][0][0]
            relations = tuple(triple[1] for triple in orig["triples"])
            for question in case["questions"]:
                paths["mh", question].add((start, relations))

            for hops, triples in (("single_hops", "triples"), ("new_single_hops", "new_triples")):
                for hop, triple, labels in zip(
                    case[hops], orig[triples], orig[triples + "_labeled"], strict=True
                ):
                    subject, relation, answer = labels[0], triple[1], hop["answer"]
                    paths["sh", hop["question"]].add((subject, (relation,)))
                    facts[f"{hop['cloze']} {answer}."].add((subject, relation, answer))

            # A rewrite can introduce a subject whose old value isn't in single_hops.
            for edit in case["requested_rewrite"]:
                subject = edit["subject"]
                prefix = edit["prompt"].format(subject)
                for target in ("target_true", "target_new"):
                    answer = edit[target]["str"]
                    facts[f"{prefix} {answer}."].add((subject, edit["relation_id"], answer))
    return paths, facts


def unique(index, key):
    matches = index.get(key, set())
    if len(matches) != 1:
        raise ValueError(f"Expected one MQuAKE match for {key!r}, found {len(matches)}")
    return next(iter(matches))


def consolidate(context, facts):
    lines = iter(context.splitlines())
    if next(lines, None) != "Here is a list of facts:":
        raise ValueError("Expected the heading 'Here is a list of facts:'")

    latest = {}
    seen = set()
    for line in lines:
        number, _, sentence = line.partition(". ")
        serial = int(number)
        if serial in seen:
            raise ValueError(f"Duplicate fact number {serial}")
        seen.add(serial)
        subject, relation, answer = unique(facts, sentence)
        key = subject, relation
        if key not in latest or serial > latest[key][0]:
            latest[key] = serial, answer
    return latest


def resolve(latest, subject, relations):
    fact_ids = []
    for relation in relations:
        if (subject, relation) not in latest:
            return None, fact_ids, {"subject": subject, "relation": relation}
        serial, subject = latest[subject, relation]
        fact_ids.append(serial)
    return subject, fact_ids, None


def audit(parquet, mquake_dir):
    paths, facts = load_mquake(mquake_dir)
    for batch in pq.ParquetFile(parquet).iter_batches(batch_size=1):
        row, = batch.to_pylist()
        metadata = row["metadata"]
        if not metadata["source"].startswith("factconsolidation_"):
            continue
        kind = metadata["source"].split("_")[1]
        latest = consolidate(row["context"], facts)
        for key, question, gold in zip(
            metadata["qa_pair_ids"], row["questions"], row["answers"], strict=True
        ):
            answer, ids, missing = resolve(latest, *unique(paths, (kind, question)))
            status = "match" if answer in gold else "different"
            yield {
                "qa_pair_id": key,
                "gold": gold,
                "latest": answer,
                "fact_ids": ids,
                "missing_edge": missing,
                "status": "missing_edge" if missing else status,
            }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path)
    parser.add_argument("mquake_dir", type=Path)
    args = parser.parse_args()
    for record in audit(args.parquet, args.mquake_dir):
        print(json.dumps(record))
