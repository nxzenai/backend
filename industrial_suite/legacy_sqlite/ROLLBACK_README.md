Frozen SQLite implementation of the Industrial Suite, kept for rollback.

Selected with INDUSTRIAL_SUITE_STORAGE=sqlite (see ../host.py). Do not develop here.

Rollback procedure

1. Set INDUSTRIAL_SUITE_STORAGE=sqlite for the backend and restart it.
2. The suite then reads and writes the SQLite files in INDUSTRIAL_SUITE_DATA_DIR
   (default backend/storage/industrial_suite): platform.db, docflow.db, copilot.db,
   inventory.db, qualityvision.db, maintenance.db, energy.db.
3. There are no dual writes. Anything written while running on MongoDB is not in
   those files. MongoDB keeps it; switching back (INDUSTRIAL_SUITE_STORAGE=mongodb)
   makes it visible again.
4. The SQLite files are not in the Docker image (.dockerignore) and container disks
   are ephemeral, so SQLite rollback in a deployed container needs a mounted
   volume holding those files.
