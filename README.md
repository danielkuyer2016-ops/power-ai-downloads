# Power AI downloads

Download the latest build from the [Releases page](https://github.com/danielkuyer2016-ops/power-ai-downloads/releases/latest).

## Linux (x86-64)

The current release contains:

- **AppImage** — download `Power-1.0.0.AppImage`, make it executable, then run it:

  ```sh
  chmod +x Power-1.0.0.AppImage
  ./Power-1.0.0.AppImage
  ```

- **Debian/Ubuntu** — download `power-ai_1.0.0_amd64.deb`, then install it:

  ```sh
  sudo apt install ./power-ai_1.0.0_amd64.deb
  ```

Python 3 must be installed and available as `python3`; the desktop package starts
Power's local server with the system Python. On first launch, open **API keys** and
enter at least one provider key. Keys stay on the computer and are not part of this
download.

## Other platforms

Android, iPhone/iPad, and Mac App Store builds are not published yet. The Android
project still needs a secure public backend and Google Play signing/submission.
Apple App Store and Mac App Store builds require macOS, Xcode, and Apple signing.
