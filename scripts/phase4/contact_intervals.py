"""Aggregate uninterrupted loaded point sets without merging different fingers."""

import json

from scripts.phase4.tables import OUT, db


def aggregate(folder):
    source = json.loads((folder / "nominal.json").read_text())
    labels = folder / "body-map.jsonl"
    with labels.open("w") as stream:
        for m in source:
            for i, name in enumerate(m["names"]):
                stream.write(
                    json.dumps(
                        {
                            "task_id": ["lift", "stack", "sort"].index(m["task"]),
                            "episode": m["episode"],
                            "profile": int(m["profile"] == "3b"),
                            "other_id": i,
                            "body": name,
                        }
                    )
                    + "\n"
                )
    db.execute(f"""copy (
        with per_tick as (
          select task_id,episode,profile,cube_id,other_id,tick,
          sum(normal_ns) load_ns,sum(tangent_ns) shear_ns,min(separation_m) min_m
          from '{folder}/contacts.parquet' where normal_ns>1e-8 group by all
        ), numbered as (
          select *, tick-row_number() over(partition by task_id,episode,profile,cube_id,other_id order by tick) block_id
          from per_tick
        ), spans as (
          select task_id,episode,profile,cube_id,other_id,block_id,
          min(tick) first_tick,max(tick) last_tick,count(*)/240.0 duration_s,
          sum(load_ns) accumulated_normal_ns, max(load_ns) peak_normal_ns, sum(shear_ns) accumulated_tangent_ns, min(min_m) min_separation_m
          from numbered group by all
        )
        select * exclude(block_id),
          (first_tick-lag(last_tick) over(partition by task_id,episode,profile,cube_id,other_id order by first_tick)-1)/240.0 interruption_s
        from spans join read_json_auto('{labels}') using(task_id,episode,profile,other_id)
    ) to '{folder}/contact_intervals.parquet' (format parquet,compression zstd)""")


if __name__ == "__main__":
    for directory in (OUT, OUT / "action_proxy"):
        aggregate(directory)
