// Compile only, in a sandbox with no access to physical GPUs.
#include "pipeline.hpp"
#include "../../src/shaders/tuned/TunedNetworks.h"
#include <unistd.h>
int main(){
 if(!access("/dev/dri",F_OK)||!getenv("XEFG_EXPORT")||!getenv("NO_DISPATCH"))return 2;
 init();
 const auto& conv=TunedFlowConvs[2];
 ofstream file("refine.spv",ios::binary);
 file.write((const char*)conv.blob,conv.size);file.close();
 vector<Binding> bindings;
 for(U i=0;i<8;i++) bindings.push_back({i,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER});
 Pass p;p.build("refine",bindings,V(12),32);
 finish();
}
