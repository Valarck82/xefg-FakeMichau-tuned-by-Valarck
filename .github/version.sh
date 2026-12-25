# Sets title, tag, zip and build from CHANGELOG.md's first entry, "## Build 26+vlck v12 (build 83)": FakeMichau's release it
# has the latest changes of, this fork's version and its build number. src/TunedVersion.h, which the menu and the log show, has to say the same
heading=$(grep -m1 '^## ' CHANGELOG.md)
[[ $heading =~ ^'## '('Build '([0-9]+)'+vlck '(v[0-9.]+))' (build '([0-9]+)')'$ ]] || { echo "::error::CHANGELOG.md's first entry: $heading"; exit 1; }
title=${BASH_REMATCH[1]} build=${BASH_REMATCH[4]}
tag=build-${BASH_REMATCH[2]}+vlck-${BASH_REMATCH[3]} zip=dlssg-to-xefg-${BASH_REMATCH[2]}-vlck-${BASH_REMATCH[3]}.zip
source=$(tr -d '\r' < src/TunedVersion.h | sed -n 's/^#define VLCK_[A-Z]* "\{0,1\}\([^"]*\)"\{0,1\}$/\1/p' | head -3 | paste -sd'|')
[[ $source == "${title/+/|}|$build" ]] || { echo "::error::CHANGELOG.md says $title, build $build, but src/TunedVersion.h is $source"; exit 1; }
