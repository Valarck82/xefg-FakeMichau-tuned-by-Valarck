# Sets title, tag, zip and build from CHANGELOG.md's first entry, "## Build 26+vlck v12 (build 83)": FakeMichau's release it
# has the latest changes of, this fork's version and its build number. src/TunedVersion.h, which the menu and the log show, has to say the same
source=$(tr -d '\r' < src/TunedVersion.h | sed -n 's/^#define VLCK_[A-Z]* "\{0,1\}\([^"]*\)"\{0,1\}$/\1/p' | head -3 | paste -sd'|')
# A version that ends in " test" is only to be tried. CHANGELOG.md says nothing of it, and release.yml doesn't publish it
if [[ $source =~ ^('Build '([0-9]+))'|vlck '(v[0-9.]+)' test|'([0-9]+)$ ]]; then
  title="${BASH_REMATCH[1]}+vlck ${BASH_REMATCH[3]} test" build=${BASH_REMATCH[4]}
  tag=build-${BASH_REMATCH[2]}+vlck-${BASH_REMATCH[3]}-test zip=dlssg-to-xefg-${BASH_REMATCH[2]}-vlck-${BASH_REMATCH[3]}-test$build.zip
else
  heading=$(grep -m1 '^## ' CHANGELOG.md)
  [[ $heading =~ ^'## '('Build '([0-9]+)'+vlck '(v[0-9.]+))' (build '([0-9]+)')'$ ]] || { echo "::error::CHANGELOG.md's first entry: $heading"; exit 1; }
  title=${BASH_REMATCH[1]} build=${BASH_REMATCH[4]}
  tag=build-${BASH_REMATCH[2]}+vlck-${BASH_REMATCH[3]} zip=dlssg-to-xefg-${BASH_REMATCH[2]}-vlck-${BASH_REMATCH[3]}.zip
  # A beta of it says so in its zip's name, and isn't published: the last build has none
  beta=$(tr -d '\r' < src/TunedVersion.h | sed -n 's/^#define VLCK_BETA " BETA \([0-9]*\)"$/\1/p')
  [[ $beta ]] && zip=${zip%.zip}-beta$beta.zip
  [[ $source == "${title/+/|}|$build" ]] || { echo "::error::CHANGELOG.md says $title, build $build, but src/TunedVersion.h is $source"; exit 1; }
fi
