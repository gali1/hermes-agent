# preservation

Passive, local, zero-LLM file preservation: a structure backup
(`~/.hermes/file-folder-structure-backup.db`) and a full-content file
archive (`~/.hermes/script-archive.db`) captured by hooks and a watcher.

**Opt-in (disabled by default).** Bundled standalone plugins only load when
listed in `plugins.enabled`:

```bash
hermes plugins enable preservation
hermes plugins list          # shows: preservation  enabled
```

## What it records

| Surface | What it does |
|---|---|
| `pre_tool_call` / `post_tool_call` hooks | Record the state of paths a tool call names (write_file, patch, terminal, execute_code) before and after the call, with a real pass/fail result for terminal runs. |
| `hermes archive` CLI (also `hermes-archive` when the plugin dir is on disk) | `status`, `history`, `search`, `find`, `versions`, `get`, `diff`, `restore`, `undo`, `prune`, `baseline`, `watch`. |
| Watcher (`hermes archive watch`) | inotify + periodic reconcile + `catch_up()` over `~/.hermes/{scripts,plugins,skills,memories,cron,scratch}`. |

Both databases live in `$HERMES_PRESERVATION_ROOT` (default `~/.hermes`); one
pair of DBs is shared by every profile. They are created on first use with
mode 0600; larger compressed blobs go to `~/.hermes/archive-blobs/`.

## Safety rules

- Read-only toward watched files: it never writes, moves or deletes them.
  `restore --apply` and `undo --apply` are the only mutating verbs.
- Dates are simulation-free: every capture records what lstat() returns.
- Restores preview by default; `--apply` is required, and `--overwrite` is a
  separate flag for retargeting symlinks. Restores never delete new entries.
- The pre-hook is fail-closed only when the pre-change record cannot be saved
  (`block_on_error: true`); everything else logs and continues.

## Configuration (`~/.hermes/config.yaml`, `preservation:` section)

```yaml
preservation:
  watch_roots: [~/.hermes/scripts, ~/.hermes/plugins, ~/.hermes/skills,
                ~/.hermes/memories, ~/.hermes/cron, ~/.hermes/scratch]
  exclude_names: [node_modules, __pycache__, .venv, venv, .git]
  exclude_paths: [~/.hermes/installs, ~/.hermes/cache/pruned, ~/.hermes/gc-quarantine]
                 # /proc /sys /dev /run are always excluded in code (pseudo-filesystems)
  hook_max_entries: 3000      # cap per recursive hook scan
  hook_busy_ms: 8000          # sqlite busy timeout inside hooks (host kills hooks at 30 s)
  block_on_error: true
  min_free_mb: 50             # refuse to archive a new blob below this free space
  scan_budget_s: 10.0
  reconcile_interval_s: 1800
```

## Watcher as a user service (Linux)

```ini
# ~/.config/systemd/user/hermes-archive-watch.service
[Unit]
Description=Hermes preservation watcher (structure backup + file archive)
[Service]
ExecStart=%h/.local/bin/hermes-archive watch
Restart=on-failure
RestartSec=10
Nice=10
MemoryMax=500M
MemorySwapMax=0
[Install]
WantedBy=default.target
```

`systemctl --user enable --now hermes-archive-watch.service`

The watcher is optional: hook captures still run whenever the plugin is
enabled; the watcher adds inotify/reconcile/catch-up coverage for files
changed outside hook-watched tools.

## Disabling

```bash
hermes plugins disable preservation
systemctl --user disable --now hermes-archive-watch.service
```
