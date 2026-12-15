# Overnight evaluation: 191 recent jobs, comment quality, load and footprint

Plan 031, ticket poo#210528, 2026-12-12. Both Qwen4 arms answered 191 recent o3 failures on the same
host, in one interleaved run, with the host sampled every 15 s. Quality is read against the ticket the
job itself cites; cost is read from load, RSS, tokens and time.

## Sample and method

30-day scan of failed and incomplete o3 jobs (1,600): 491 name a ticket in their own log or
comments. At most 3 jobs per ticket → **191 jobs over 81 tickets**, plus the 19 ticket-linked jobs of
the 030 round. Both arms: same tool revision (`openqa-llm-investigate` digest `d968cdcf17cc`), same
build (`b13151`), `-t 32`, `--parallel 1`, `--ctx-size 65536`, one server each on w26 (`:8082`
candidate, `:8083` control), requests interleaved per job from a fixed seed. Production `:8080` was not
touched.

## Quality

**Mechanical ticket overlap** — does the comment share the ticket's module names and distinctive
strings (81 tickets: 56 yielded signatures, 10 had text but no signature, 15 were unreadable):

| Arm | both | module only | string only | none |
|---|---|---|---|---|
| GSQ-RCO (candidate) | 10 | 52 | 3 | 126 |
| UD-Q4_K_M (control) | 12 | 51 | 3 | 125 |

**Hand check of the 12 lowest-numbered tickets**, reading each ticket body and both comments:

| Case | Ticket cause | What the comments did |
|---|---|---|
| 6391064 | `ima_setup`: root is btrfs, test needs ext4 | both name exactly that — match |
| 6391076 | `boot_to_desktop`: UEFI Synchronous Exception | both name the OVMF/ArmCpuDxe crash — match |
| 6393422 | `keymap_or_locale`: wrong console selected | both name the missing `linux-login` needle after `alt-f1`, neither names the console cause — partial |
| 6391201 | `virtman_view` (sporadic) | both name the missing `virtman-edit-menu` needle; control adds the libvirt `virtqemud` timeout |
| 6394225 | `tvm` (fails since build) | both name `tune_simple_template.py` exit 1, no error output — identical |
| 6391229 | `verify_efi_mok` | both name `grub2-mkconfig` exit 127 on a systemd-boot system — identical |
| 6391020 | `network_bonding_setup`: kea config error | both name the failed `podman pull` of the kea image (no arm64 manifest) — identical |
| 6390991 | `disable_grub_timeout` | both name the `remote_target` systemd-boot needle miss; ticket's module is not the failing one |
| 6393643 | `seahorse` (2019) | both name the job's real failure, `wine` zypper 104; the ticket is unrelated to this job |
| 6397356 | `updates_packagekit_gpk` (Leap 15.5) | both name `chromium` needle and `graphicsMagick`; the ticket is unrelated; classes differ (Test issue vs Infrastructure) |
| 6391208 | GNOME X11 cleanup ticket | both analyse the job's yast2 needle failures; the ticket is a task, not a failure |
| 6390962 | `qgis`: keyring popup | both name the zypper dependency failure (missing private Qt API); the ticket names a different cause |

**The two arms are the same model in every case.** No job where one explained the failure and the
other did not, no contradiction. Differences are depth (control names one more contributing fact in
two cases, candidate is terser) and class (one case differed).

**What the mechanical score means.** It measures overlap with the ticket, and the ticket is often a
stale or unrelated reference the log cites elsewhere: 5 of the 12 hand-checked jobs cite a ticket that
is not their failure. So `none` is mostly a reference problem, and `both` can still be a partial match.
The score separates the arms by two jobs (10 vs 12), which the hand check does not confirm as a quality
difference.

**Prefill attribution superseded.** The ranking in this record stands, but its prefill gap is
configuration, not the weights: GSQ-RCO ran `f16` KV and an MTP draft where the control ran
`q8_0` KV. With matched flags the penalty is 1.15x, not the ratio this run reports
([qwen4_flag_decomposition.md](qwen4_flag_decomposition.md)).

## Cost

Per-arm figures over 191 answered jobs each, 0 errors:

| Metric | GSQ-RCO (candidate) | UD-Q4_K_M (control) |
|---|---|---|
| answered / errors | 191 / 0 | 191 / 0 |
| median per job | 79.2 s | **77.1 s** |
| p90 per job | 163.3 s | **149.8 s** |
| max per job | **684.6 s** | 394.0 s |
| jobs over 300 s | 5 | 5 |
| load1 mean / peak during requests | **30.4** / 88.5 | 31.4 / 92.9 |
| server RSS median | **58.7 GB** | 99.6 GB |
| server RSS peak | **62.2 GB** | 102.1 GB |
| prompt tokens median | 5,234 | 5,417 |
| predicted tokens median | 356 | 335 |
| prefill tok/s median | 17.6 | **23.8** |
| decode tok/s median | **4.2** | 3.2 |

The tail is one job: 6398839, 33,895 prompt tokens, candidate 684.6 s against control 394.0 s. It is
the same failure and the same prompt size, so it is the candidate's prefill rate on a 33k prompt, not
contention (load 79 both sides).

The memory gap is mostly configuration, not weights: the control runs `--cache-ram 65536`, a 64 GB
prompt cache, which the candidate's flag set does not include. Comparable would be ~58 GB against
~35 GB (control without its cache), still the candidate's favour by the smaller quant, at the price of
the 41 GB n-gram table in page cache.

## Decision

The ranking does not change. On 191 jobs the arms are indistinguishable in what they explain, the
mechanical score differs by two jobs in favour of the control, and the hand check finds no case where
one is right and the other wrong. The candidate is cheaper in RAM (mostly by not carrying the 64 GB
cache), slower to prefill and faster to decode, and has the one bad tail at 33k prompt tokens.

`UD-Q4_K_M` stays the o3 backend, GSQ-RCO stays on w38 for coding. A comment-quality gate needs a
labelled cause per job — 5 of 12 hand-checked jobs cite a ticket unrelated to their failure — and a
tool that shows the lines above the first symptom; neither is a model choice.
