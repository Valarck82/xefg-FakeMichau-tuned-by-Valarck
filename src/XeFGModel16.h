// XeFG's model 16: its multi frame network (model 15, CM kernels) on HLSL shaders, as model 18 is model 17's. XeFG wants
// it above one generated frame on GPUs that can't run CM kernels, but no libxess_fg.dll has it. Intel's drivers 101.8531
// and 101.8626 still carry its shaders, in an igxess_fg.dll the user has to put next to this dll (XeFGModel16Shaders). This
// puts them and a description of the network into the loaded libxess_fg.dll's own tables: model 15's network and weights,
// read from that dll, with the thread groups and tensor formats model 18 has where 17 has CM's. Any GPU runs it
#pragma once

#include <Windows.h>

namespace XeFGModel16
{
	// Whether module is a build whose tables this knows, only looks at its header. Replaces the module before
	bool Locate(HMODULE module);

	// libxess_fg.dll can take it, or has it already. Doesn't say whether its shaders are there
	bool Available();

	// Intel's file with the shaders is there and as expected. Looks for it the first time, for good, and warns about one
	// that isn't as expected
	bool HasShaders();

	// Adds the model the first time. No context of this dll may be in creation meanwhile, XeFG reads the tables there.
	// False without the shaders, and when it failed, then it isn't Available any more
	bool Prepare();

	// XeFG couldn't create a context with it: not available from now on
	void Disable();
} // namespace XeFGModel16
