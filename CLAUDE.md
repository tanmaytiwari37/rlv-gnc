# CLAUDE.md — Project Rules for RLV GNC

## Workflow Rules

1. **Work bottom-up** — never move on while a lower walkthrough step fails.
2. **Never tune gains/limits/filters or disable loops to hide a bug** — fix the root cause.
3. **Max 3 attempts per hypothesis, max 6 sim runs per task** — then stop and update docs/SESSION_HANDOFF.md.
4. **Logic lives in src/**, never in walkthrough/ scripts.
5. **Tests use assert**, never return.
6. **One bug fix per commit**, with a test.

## Development Practices

- Write tests before or alongside fixes.
- Keep walkthrough/ scripts as thin verification harnesses only.
- All physics/control logic belongs in src/rlv_gnc/.
- Use `uv run pytest` for testing.
- Commit messages: "scope: short description" (e.g., "tests: fix sign test asserts").

## Sign/Frame Convention Reminders

- Frame: FRD (Forward-Right-Down) body, UEN (Up-East-North) inertial
- Quaternion: Hamilton [w, x, y, z], q_IB rotates body → inertial
- Gimbal: δx → yaw (Mz), δy → pitch (My)
- Engine at r_T = [-10, 0, 0] (10m forward of CM in body frame)
- M = r_T × T_body → +δy gives -My (pitch DOWN), +δx gives +Mz (yaw RIGHT)