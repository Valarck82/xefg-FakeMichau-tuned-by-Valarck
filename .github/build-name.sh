# Prints the name of the zip built from HEAD: its build number and a hash of everything that goes into the dll. Commits that
# only change the texts or the workflows keep the name, so release.yml finds the zip that build.yml made from the same source
build=$(sed -n 's/.*"dlssg-to-xefg (Valarck) build {}", \([0-9]*\)).*/\1/p' src/Plugin.cpp)
source=$(git ls-tree HEAD src third_party dlssg-to-xefg.sln dlssg-to-xefg.vcxproj LICENSE | sha256sum | cut -c1-12)
echo "dlssg-to-xefg.tuned-by-valarck.build${build:?not found in src/Plugin.cpp}.$source"
