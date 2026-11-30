"""Persistent allocation limit for the single-dispatcher Embodied AI queue."""
import argparse
from pathlib import Path
import sqlite3

DATABASE = Path(__file__).resolve().parent / "gpu-state" / "queue.sqlite"
LIMIT = 5
SKIPPED = "Skipped before dispatch: five consecutive Colab T4 allocation failures. Queue paused."

# The installed worker records subprocess exceptions in jobs.error. Match the
# allocation command specifically, including its session name, for both
# CalledProcessError and TimeoutExpired.
ALLOCATION_ERROR = """instr(NEW.error,
    '''new'', ''-s'', ''embodied-queue-' || NEW.id || ''', ''--gpu'', ''T4''') > 0"""


def install(db):
    # Install atomically, including on an already-running dispatcher.
    db.execute("BEGIN IMMEDIATE")
    db.execute("""CREATE TABLE IF NOT EXISTS colab_allocation_limit (
        id INTEGER PRIMARY KEY CHECK (id = 1), failures INTEGER NOT NULL
    )""")
    first_install = not db.execute("SELECT 1 FROM colab_allocation_limit").fetchone()
    if first_install:
        failures = 0
        for job, status, error in db.execute(
            "SELECT id, status, error FROM jobs ORDER BY id DESC"
        ):
            if status == "passed":
                break
            if error and f"'new', '-s', 'embodied-queue-{job}', '--gpu', 'T4'" in error:
                failures += 1
                if failures == LIMIT:
                    break
            elif error and any(f"'{cmd}', '-s', 'embodied-queue-{job}'" in error
                               for cmd in ("upload", "exec", "download", "stop")):
                break
        db.execute("INSERT INTO colab_allocation_limit VALUES (1, ?)", (failures,))

    paused = f"(SELECT failures FROM colab_allocation_limit WHERE id=1) >= {LIMIT}"
    skip_verified = f"UPDATE jobs SET status='failed', error='{SKIPPED}' WHERE status='verified'"
    db.execute(f"""CREATE TRIGGER IF NOT EXISTS colab_count_allocation_failure
        AFTER UPDATE OF status ON jobs
        WHEN OLD.status='running' AND NEW.status='failed' AND {ALLOCATION_ERROR}
        BEGIN
            UPDATE colab_allocation_limit SET failures=min(failures+1, {LIMIT});
            {skip_verified} AND {paused};
        END""")
    db.execute(f"""CREATE TRIGGER IF NOT EXISTS colab_hold_verified
        AFTER UPDATE OF status ON jobs WHEN NEW.status='verified' AND {paused}
        BEGIN
            UPDATE jobs SET status='failed', error='{SKIPPED}' WHERE id=NEW.id;
        END""")
    db.execute("""CREATE TRIGGER IF NOT EXISTS colab_reset_on_allocation
        AFTER UPDATE OF status ON jobs WHEN OLD.status='running' AND
        (NEW.status='passed' OR NEW.error='Remote job did not complete' OR
         EXISTS (SELECT 1 FROM (
             SELECT 'upload' AS cmd UNION ALL SELECT 'exec' UNION ALL SELECT 'download'
             UNION ALL SELECT 'stop'
         ) WHERE instr(NEW.error, '''' || cmd || ''', ''-s'', ''embodied-queue-' || NEW.id || '''') > 0))
        BEGIN UPDATE colab_allocation_limit SET failures=0; END""")
    db.execute(skip_verified + " AND " + paused)
    db.commit()


def resume(db):
    with db:
        db.execute("UPDATE colab_allocation_limit SET failures=0")
        db.execute("UPDATE jobs SET status='verified', error=NULL WHERE error=?", (SKIPPED,))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["install", "resume"])
    args = parser.parse_args()
    with sqlite3.connect(DATABASE) as db:
        install(db)
        if args.action == "resume":
            resume(db)
        print("Consecutive allocation failures (capped at five):",
              db.execute("SELECT failures FROM colab_allocation_limit").fetchone()[0])
