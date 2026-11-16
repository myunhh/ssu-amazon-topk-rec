# Chrome status check: current values unavailable

At 2026-11-13 20:10:15 UTC (2026-11-14 05:10:15 Asia/Seoul), the current leaderboard and quota could not be read. Chrome was running and its extension listed the existing competition leaderboard tab, but native Chrome access returned `Computer Use server error -10005: cgWindowNotFound`; the combined `cua.getTab` entry point returned `Cannot read properties of undefined (reading 'timeoutMs')`.

The authorized Orca Computer Use fallback reported Accessibility permission `not-granted` and no Chrome windows. Its permission check opened Settings, but no permission was changed. A fresh-tab attempt also failed with the extension error; it created an agent-owned `about:blank` tab, and an explicit close attempt failed with the same error. Agent-created tabs are ephemeral.

The most recent successfully observed values remain the **historical** 17:45 UTC observations in [deadline_check.md](deadline_check.md): first place 0.07811, `m_yunhh` second at 0.07589, and two submissions remaining. These are not a current recheck and may have changed. No file was uploaded or submitted in this attempt.

At 2026-11-13 20:11:55 UTC, the documented Orca `get-app-state --restore-window` attempt failed with code `permission_denied` and the message: `Accessibility permission is required for Orca Computer Use. Run \`orca computer permissions\` or open Settings > Computer Use, grant Accessibility to Orca Computer Use, then retry.` No permission or setting was changed.

At 2026-11-13 20:13:46 UTC, resetting the computer-use session and using the canonical `cua.getTab('1861019757', {browser:'chrome'})` entry point still returned `Cannot read properties of undefined (reading 'timeoutMs')`. No upload or score access occurred.

At 2026-11-13 20:20:07 UTC, the `omo:browser` read-only doctor reported state `no-cli`: the `bsk` CLI was not installed, the daemon was not running, Chrome's BrowserSkill extension was not registered, and `browsersConnected` was empty. Chrome was identified as the default and in-use browser. No installation, daemon start, browser launch, upload, or score access was performed.

At 2026-11-13 20:23:31 UTC, an isolated `browser.user.claimTab('1861019757')` call returned successfully. A separate documented read-only `playwright.evaluate` call, with an explicit `timeoutMs` option, returned `Cannot read properties of undefined (reading 'timeoutMs')`. Thus tab claim succeeded in this diagnostic; the page observation failed. No upload or score access occurred.
