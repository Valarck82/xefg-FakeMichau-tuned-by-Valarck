// Compile one SPIR-V kernel with the patched RADV of patch_mesa.py on its null device: body.bin and config.json in the
// current directory. usage: compile_null <file.spv> [tables [push constants' bytes]]. The tables are sets of descriptors more, which are XeFG's own
// (overclockers_objects.py), with commas between them and a letter for each descriptor, b: buffer, t: sampled image, i: storage image. Nothing is dispatched and no GPU is needed.
#include <vulkan/vulkan.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <vector>
using namespace std;
#define CK(x) if(auto e=(x);e){fprintf(stderr,"err %d line %d\n",e,__LINE__);return 1;}
int main(int c,char**v){
 VkApplicationInfo a{VK_STRUCTURE_TYPE_APPLICATION_INFO};a.apiVersion=VK_API_VERSION_1_3;
 VkInstanceCreateInfo ic{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};ic.pApplicationInfo=&a;VkInstance I;CK(vkCreateInstance(&ic,0,&I));
 uint32_t n=1;VkPhysicalDevice g;vkEnumeratePhysicalDevices(I,&n,&g);
 VkPhysicalDeviceProperties pr;vkGetPhysicalDeviceProperties(g,&pr);printf("%s %x\n",pr.deviceName,pr.deviceID);
 VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};f13.shaderIntegerDotProduct=f13.subgroupSizeControl=f13.computeFullSubgroups=f13.maintenance4=1;
 float p=1;VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,0,0,0,1,&p};
 VkPhysicalDeviceFeatures f0{};f0.shaderInt16=1;
 // The matrix kernels' (overclockers_objects.py). The chips before RDNA 3 don't have the extension
 VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};f12.shaderInt8=f12.vulkanMemoryModel=f12.storageBuffer8BitAccess=1;
 VkPhysicalDeviceCooperativeMatrixFeaturesKHR fm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,&f12,1};
 uint32_t en=0;vkEnumerateDeviceExtensionProperties(g,0,&en,0);vector<VkExtensionProperties> ex(en);vkEnumerateDeviceExtensionProperties(g,0,&en,ex.data());
 bool cm=false;for(auto&e:ex)cm|=!strcmp(e.extensionName,VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
 const char*names[]={VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME};if(cm)f13.pNext=&fm;
 VkDeviceCreateInfo dc{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,&f13,0,1,&q,0,0,uint32_t(cm),names,&f0};VkDevice D;CK(vkCreateDevice(g,&dc,0,&D));
 vector<VkDescriptorSetLayoutBinding> b;for(uint32_t i=0;i<8;i++)b.push_back({i,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,0});
 VkDescriptorSetLayoutCreateInfo lc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,0,0,8,b.data()};VkDescriptorSetLayout L;CK(vkCreateDescriptorSetLayout(D,&lc,0,&L));
 vector<VkDescriptorSetLayout> sets{L};
 // A set for each group between the commas. s: XeFG's linear sampler that clamps, a constant in the code
 VkSamplerCreateInfo sc{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,0,0,VK_FILTER_LINEAR,VK_FILTER_LINEAR,VK_SAMPLER_MIPMAP_MODE_LINEAR,VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE};
 sc.maxAnisotropy=1;sc.maxLod=VK_LOD_CLAMP_NONE;VkSampler S;CK(vkCreateSampler(D,&sc,0,&S));
 for(const char*t=c>2?v[2]:"";*t;){vector<VkDescriptorSetLayoutBinding> o;
  for(;*t&&*t!=',';t++)o.push_back({uint32_t(o.size()),*t=='s'?VK_DESCRIPTOR_TYPE_SAMPLER:*t=='t'?VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:*t=='i'?VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,*t=='s'?&S:0});
  if(*t)t++;
  VkDescriptorSetLayoutCreateInfo oc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,0,0,uint32_t(o.size()),o.data()};sets.emplace_back();CK(vkCreateDescriptorSetLayout(D,&oc,0,&sets.back()));}
 VkPushConstantRange r{VK_SHADER_STAGE_COMPUTE_BIT,0,c>3?uint32_t(atoi(v[3])):c>2?64u:48u};VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,0,0,uint32_t(sets.size()),sets.data(),1,&r};VkPipelineLayout PL;CK(vkCreatePipelineLayout(D,&pl,0,&PL));
 ifstream f(v[1],ios::binary);vector<char> s((istreambuf_iterator<char>(f)),{});
 VkShaderModuleCreateInfo m{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,0,0,s.size(),(uint32_t*)s.data()};VkShaderModule M;CK(vkCreateShaderModule(D,&m,0,&M));
 VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,0,32};
 VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
 ci.stage={VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,&sg,VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT,VK_SHADER_STAGE_COMPUTE_BIT,M,"main"};ci.layout=PL;
 setenv("XEFG_EXPORT","1",1);
 VkPipeline P;CK(vkCreateComputePipelines(D,0,1,&ci,0,&P));
}
