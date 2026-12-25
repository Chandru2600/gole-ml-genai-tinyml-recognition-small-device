# Free physical-device testing options for the Q2 TFLite benchmark

Researched 2026-12-25 (web search + official pages opened the same day).
No accounts were created and nobody was contacted.

Question: can we legitimately run our custom TFLite benchmark APK on a
real physical device for free, without a purchase or payment card, and
would the result count as an on-device measurement?

Short answer: **free routes exist on paper (Firebase Test Lab Spark,
Sauce Labs trial), but none is usable by us right now** — every route
needs an account we are not authorised to create, and we do not yet have
a built APK (no JDK/Android SDK on this machine). Until the user
authorises using/creating an account **and** an APK is built, we have no
on-device measurement and must not claim one.


## V2 update (2026-12-25, later the same day)

The APK blocker is gone: the debug APK now builds locally
(19,298,771 bytes, SHA-256
`d876174ce3d620c97345bc842bdc9968d0e7b23df8374ad1c7a3cb9046a82c75`,
host unit tests 7/7 pass), and the ESP32-S3 firmware compiles
(375,376-byte binary). What has NOT changed: every free cloud route
still needs an account we are not authorised to create/use, no
physical phone/board is available, and the sandbox has no `/dev/kvm`
so no emulator run was attempted (an emulator result would not count
as a device measurement in any case). The research conclusions below
stand; the recommended path is now simply: install the built APK on
any physical Android phone (or, with the user's own Google account,
Firebase Test Lab Spark physical runs / Device Streaming), run the
stored-image benchmark, and commit the exported JSON with the exact
device model and Android version. Still no on-device measurement
exists and none is claimed.

## Options checked

### 1. Firebase Test Lab (Google) — genuinely free tier, account required

- Official quotas page: Spark plan (no-cost) allows up to 15 test runs
  per day in total — 10 on virtual devices, **5 on physical devices**.
  Blaze (pay-as-you-go) gives 30 free physical-device minutes/day, then
  $5/hour per physical device. Android Device Streaming on Spark gives
  30 no-cost minutes per project per month.
  Source: https://firebase.google.com/docs/test-lab/usage-quotas-pricing
  (opened 2026-12-25).
- Fit: 5 physical runs/day is plenty for one benchmark APK. But it needs
  a Google account + Firebase project (account creation — not authorised
  for us), and Test Lab runs instrumentation/Robo/Game Loop tests, so
  extracting our exported benchmark JSON needs an instrumentation test
  that runs the benchmark and logs/returns the numbers; a Robo test
  tapping through the UI would be fragile and may not retrieve the file.
  Android Device Streaming (30 min/month on Spark) would allow manual
  interaction with a real device from Android Studio instead.
- Would it count? Yes, **if a physical device is selected** and the
  device model/Android version are recorded from the run. Caveats to
  declare: it is a cloud-hosted phone, not a "small device"/MCU, and
  thermal/load conditions differ from a phone in hand. It supports an
  "on-device (cloud physical phone)" latency claim, not an ESP32 claim.

### 2. Sauce Labs — free trial, no card, account required

- Official sign-up page: "Get your free account today. No credit card
  required"; free 28-day trial includes instant access to real devices
  and 60 Automated and Live Testing minutes.
  Source: https://saucelabs.com/sign-up (opened 2026-12-25).
- Fit: 60 minutes on a real device is enough to install the APK, run the
  stored-image benchmark and read the results screen. Getting the
  exported JSON file off the device is the weak point in a manual live
  session (share sheet has nowhere useful to send it); screenshots of
  the results screen or an automated session that reads UI text/logs
  would be needed, and that limitation must be declared.
- Account creation is required — not authorised for us. Trial is
  one-time (28 days / 60 minutes), not a recurring free tier.
- Would it count? Yes for a real-device session (not emulator/simulator,
  which the trial also offers — the report must state which was used),
  with the same cloud-phone caveats as above.

### 3. BrowserStack App Live / App Automate — trial, card terms unclear

- BrowserStack's own page describes uploading an APK and testing on real
  Android devices, starting from a free-trial sign-up:
  https://www.browserstack.com/android-app-debugging
- Trial allowances (30 min App Live, 100 min App Automate) and the
  absence of a published credit-card requirement come from third-party
  comparisons checked in December 2026, e.g.
  https://testingbot.com/browserstack-alternative — BrowserStack's own
  pages found in search did not state the card requirement either way,
  and other third-party pages conflict. Treat "no card" as **unverified**
  for BrowserStack. One comparison also reports App Live trial sessions
  capped at 1 minute per device, which would make install + benchmark +
  read-out very tight.
- Account creation required regardless — not authorised for us.
- Would it count? Same as Sauce: yes for real-device sessions, with
  cloud-phone caveats, if the export/read-out problem is solved.

### 4. AWS Device Farm — free minutes, but card-backed account

- Official pricing page: one-time free trial of 1,000 device minutes
  (limited-time, standard 250), then $0.17 per device minute:
  https://aws.amazon.com/device-farm/pricing/ (opened 2026-12-25).
- The pricing page does not mention payment method, but an AWS account
  itself requires a valid payment method and phone verification before
  use (summarised from AWS sign-up requirements at
  https://fshy.ajam.dev/p/amazon/compute--aws-device-farm/ ). That fails
  our "no payment card" criterion even though the trial minutes are free.
- Would it count? Yes (real devices), but it is disqualified on the
  card/account requirement.

## Conclusion (honest)

- It would be wrong to claim free physical-device testing is impossible:
  Firebase Test Lab's Spark plan (5 physical runs/day) and Sauce Labs'
  no-card trial (60 real-device minutes) are legitimate free routes.
- It would be equally wrong to claim we used one. Blockers today:
  1. No APK exists — this machine has no JDK/Android SDK, so the Android
     benchmark app is unbuilt source only.
  2. Every route requires creating/using an account (Google/Firebase,
     Sauce, BrowserStack, AWS); we have no authorised account and were
     instructed not to create one.
  3. AWS additionally requires a payment card on the account.
- Recommended path if the user wants a real number before submission:
  build the APK (Android Studio), then either run it on any physical
  Android phone in hand (best: declare model/Android version, commit the
  exported JSON) or, with the user's own Google account, use Firebase
  Test Lab Spark physical-device runs / Android Device Streaming.
- Until one of those happens, Q2 reporting must state plainly: host-side
  benchmark only, Android + ESP32-S3 deployment code complete but
  unbuilt/unrun, **no on-device measurement**. A cloud phone result, if
  obtained later, must be labelled as such and never presented as
  small-device/MCU performance.
