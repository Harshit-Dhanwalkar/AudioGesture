// Settings
#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <vector>

#include "audiogesture/control/Settings.h"
#include "check.h"

int main() {
  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() / "audiogesture_settings_test";
  fs::remove_all(dir);
  const std::string path = (dir / "sub" / "settings.ini").string();

  Settings missing;
  CHECK(!missing.load(path)); // No file: false, defaults kept
  CHECK_NEAR(missing.restLength, 0.45, 1e-6);

  Settings a;
  a.restLength = 0.62f;
  a.refHeight = 0.33f;
  a.segSec = 2.f;
  a.pitchOn = true;
  a.temporalDenoise = false;
  a.boostMode = 2;
  a.gridStyle = 1;
  a.calibrated = true;
  a.effects = false;
  CHECK(a.save(path)); // Creates directory too

  Settings b;
  CHECK(b.load(path));
  CHECK_NEAR(b.restLength, 0.62, 1e-4);
  CHECK_NEAR(b.refHeight, 0.33, 1e-4);
  CHECK_NEAR(b.segSec, 2.0, 1e-6);
  CHECK(b.pitchOn && !b.temporalDenoise && b.boostMode == 2 && b.gridStyle == 1);
  CHECK(b.calibrated && !b.effects);
  CHECK(!Settings{}.calibrated); // A fresh install has not calibrated

  // Hand-edited nonsense: ignored or clamped, never fatal
  {
    std::ofstream o(path, std::ios::trunc);
    o << "rest_length = 99\nref_height = banana\nsegment_seconds=-5\nlow_light_boost = 7\n"
         "this line has no equals\nunknown = 3\npitch = maybe\n= \n# comment only\n";
  }
  Settings c;
  CHECK(c.load(path));
  CHECK_NEAR(c.restLength, 1.2, 1e-6); // Clamped to maximum
  CHECK_NEAR(c.refHeight, 0.45, 1e-6); // Unparsable: default kept
  CHECK_NEAR(c.segSec, 1.0, 1e-6);     // Clamped to minimum
  CHECK(c.boostMode == 2);             // Clamped
  CHECK(!c.pitchOn);                   // Unparsable: default kept

  CHECK(!Settings::defaultPath().empty());

  // presetPath()/defaultPath() read XDG_CONFIG_HOME, so point that at our own scratch directory
  // before touching either - otherwise these would read and write real ~/.config
  char *oldXdg = std::getenv("XDG_CONFIG_HOME");
  const std::string savedXdg = oldXdg ? oldXdg : "";
  setenv("XDG_CONFIG_HOME", (dir / "xdg").string().c_str(), 1);

  // Presets: each of 9 slots gets its own path, distinct from default settings file and from each
  // other; out-of-range slots clamp instead of producing a bogus path
  {
    std::vector<std::string> paths;
    for (int slot = 1; slot <= 9; ++slot) {
      const std::string p = Settings::presetPath(slot);
      CHECK(!p.empty());
      CHECK(p != Settings::defaultPath());
      CHECK(std::find(paths.begin(), paths.end(), p) == paths.end());
      paths.push_back(p);
    }
    CHECK(Settings::presetPath(0) == Settings::presetPath(1));  // Clamps low
    CHECK(Settings::presetPath(10) == Settings::presetPath(9)); // Clamps high
  }

  // existingPresetSlots(): empty until something is actually saved to a slot, then reports exactly
  // slots that exist, in order, independent of save order
  {
    for (int slot = 1; slot <= 9; ++slot) {
      fs::remove(Settings::presetPath(slot));
    }
    CHECK(Settings::existingPresetSlots().empty());

    Settings p3;
    p3.restLength = 0.77f;
    CHECK(p3.save(Settings::presetPath(3)));
    Settings p1;
    CHECK(p1.save(Settings::presetPath(1)));
    CHECK((Settings::existingPresetSlots() == std::vector<int>{1, 3}));

    Settings loaded3;
    CHECK(loaded3.load(Settings::presetPath(3)));
    CHECK_NEAR(loaded3.restLength, 0.77, 1e-4);

    for (int slot : {1, 3}) {
      fs::remove(Settings::presetPath(slot));
    }
  }

  if (oldXdg) {
    setenv("XDG_CONFIG_HOME", savedXdg.c_str(), 1);
  } else {
    unsetenv("XDG_CONFIG_HOME");
  }

  fs::remove_all(dir);
  TEST_MAIN_END();
}
