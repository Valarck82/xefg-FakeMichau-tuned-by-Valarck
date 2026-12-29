#include <vulkan/vulkan.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <string>
#include <vector>
using namespace std;
using U=uint32_t; using L=uint64_t; using V=vector<U>;
#define check(x) do { auto e=(x);if(e!=VK_SUCCESS){fprintf(stderr,"Error %d at %s:%d\n",int(e),__FILE__,__LINE__);exit(1);} }while(0)
constexpr U MB=1024*1024;
constexpr auto CS=VK_SHADER_STAGE_COMPUTE_BIT;
constexpr auto CP=VK_PIPELINE_BIND_POINT_COMPUTE;
constexpr auto GEN=VK_IMAGE_LAYOUT_GENERAL;
constexpr auto COLOR=VK_IMAGE_ASPECT_COLOR_BIT;
constexpr auto ALL=VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
constexpr auto COMP=VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
VkInstance ins; VkDevice dev; VkQueue que; VkCommandPool pool; VkCommandBuffer cmd;
VkDescriptorPool desc; VkQueryPool query; VkSampler linear;
VkPhysicalDeviceMemoryProperties mem; float period;
vector<VkDeviceMemory> allocs; vector<VkBuffer> buffers; vector<VkImage> images;
vector<VkImageView> views; vector<VkPipeline> pipes; vector<VkPipelineLayout> layouts;
vector<VkDescriptorSetLayout> setlayouts;
void init(){
 VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};app.apiVersion=VK_API_VERSION_1_3;
 VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};ci.pApplicationInfo=&app;
 check(vkCreateInstance(&ci,nullptr,&ins));
 U n=0;check(vkEnumeratePhysicalDevices(ins,&n,nullptr));vector<VkPhysicalDevice> g(n);
 check(vkEnumeratePhysicalDevices(ins,&n,g.data())); VkPhysicalDevice gpu=nullptr;
 for(auto d:g){ VkPhysicalDeviceProperties p;vkGetPhysicalDeviceProperties(d,&p);
  if(((p.deviceID==0x73df || p.deviceID==0x73bf || p.deviceID==0x73ff || p.deviceID==0x743f || p.deviceID==0x163f || p.deviceID==0x1681 || p.deviceID==0x164e) && p.vendorID==0x1002) || (p.deviceType==VK_PHYSICAL_DEVICE_TYPE_CPU && getenv("SOFTWARE"))){printf("push limit %u, buffer alignment %lu\\n",p.limits.maxPushConstantsSize,p.limits.minStorageBufferOffsetAlignment);gpu=d;period=p.limits.timestampPeriod;printf("%s, %.4f ns/tick\n",p.deviceName,period);break;}}
 if(!gpu)exit(2);
 vkGetPhysicalDeviceMemoryProperties(gpu,&mem);
 vkGetPhysicalDeviceQueueFamilyProperties(gpu,&n,nullptr);vector<VkQueueFamilyProperties> families(n);
 vkGetPhysicalDeviceQueueFamilyProperties(gpu,&n,families.data());
 U family=0;for(U i=0;i<n;i++)if((families[i].queueFlags&VK_QUEUE_COMPUTE_BIT)&&!(families[i].queueFlags&VK_QUEUE_GRAPHICS_BIT)&&families[i].timestampValidBits)family=i;
 if(getenv("BENCH_PRIMARY"))family=0;
 printf("Queue family %u\n",family);
 float priority=.5f;
 VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,nullptr,0,family,1,&priority};
 VkPhysicalDeviceVulkan13Features f{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
 f.shaderIntegerDotProduct=VK_TRUE;f.subgroupSizeControl=VK_TRUE;f.computeFullSubgroups=VK_TRUE;f.maintenance4=VK_TRUE;f.robustImageAccess=VK_TRUE;
#ifdef MEMORY_MODEL
 VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};f12.vulkanMemoryModel=VK_TRUE;f.pNext=&f12;
#endif
 VkPhysicalDeviceFeatures f0{};f0.shaderStorageImageExtendedFormats=VK_TRUE;f0.shaderInt16=VK_TRUE;f0.robustBufferAccess=!!getenv("ROBUST");
 VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,&f,0,1,&qi};di.pEnabledFeatures=&f0;
 VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR exe{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR};
 const char* ext=VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME;
 if(getenv("STATS")){f.pNext=&exe;exe.pipelineExecutableInfo=VK_TRUE;di.enabledExtensionCount=1;di.ppEnabledExtensionNames=&ext;}
 check(vkCreateDevice(gpu,&di,nullptr,&dev));vkGetDeviceQueue(dev,family,0,&que);
 VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,nullptr,VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,family};
 check(vkCreateCommandPool(dev,&pi,nullptr,&pool));
 VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,nullptr,pool,VK_COMMAND_BUFFER_LEVEL_PRIMARY,1};
 check(vkAllocateCommandBuffers(dev,&ai,&cmd));
 VkDescriptorPoolSize ds[]={{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,1024},{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,1024},{VK_DESCRIPTOR_TYPE_SAMPLER,128},{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,2048},{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,512}};
 VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,nullptr,0,256,5,ds};
 check(vkCreateDescriptorPool(dev,&dpi,nullptr,&desc));
 VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,nullptr,0,VK_QUERY_TYPE_TIMESTAMP,8192};
 check(vkCreateQueryPool(dev,&qpi,nullptr,&query));
 VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};si.minFilter=si.magFilter=VK_FILTER_LINEAR;
 si.addressModeU=si.addressModeV=si.addressModeW=VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
 check(vkCreateSampler(dev,&si,nullptr,&linear));
}
void finish(){
 vkDeviceWaitIdle(dev);
 vkDestroyCommandPool(dev,pool,nullptr);vkDestroyQueryPool(dev,query,nullptr);
 vkDestroyDescriptorPool(dev,desc,nullptr);vkDestroySampler(dev,linear,nullptr);
 for(auto t:pipes)vkDestroyPipeline(dev,t,nullptr);
 for(auto t:layouts)vkDestroyPipelineLayout(dev,t,nullptr);
 for(auto t:setlayouts)vkDestroyDescriptorSetLayout(dev,t,nullptr);
 for(auto t:views)vkDestroyImageView(dev,t,nullptr);
 for(auto t:images)vkDestroyImage(dev,t,nullptr);
 for(auto t:buffers)vkDestroyBuffer(dev,t,nullptr);
 for(auto t:allocs)vkFreeMemory(dev,t,nullptr);
 vkDestroyDevice(dev,nullptr);vkDestroyInstance(ins,nullptr);
}
void begin(){
 VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,nullptr,VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
 check(vkBeginCommandBuffer(cmd,&bi));
}
void submit(){
 check(vkEndCommandBuffer(cmd));VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};si.commandBufferCount=1;si.pCommandBuffers=&cmd;
 check(vkQueueSubmit(que,1,&si,nullptr));check(vkQueueWaitIdle(que));
}
void barrier(bool all=false){
 VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};b.srcAccessMask=all?VK_ACCESS_MEMORY_WRITE_BIT:VK_ACCESS_SHADER_WRITE_BIT;
 b.dstAccessMask=all?VK_ACCESS_MEMORY_READ_BIT|VK_ACCESS_MEMORY_WRITE_BIT:VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_SHADER_READ_BIT;
 vkCmdPipelineBarrier(cmd,all?ALL:COMP,all?ALL:COMP,0,1,&b,0,nullptr,0,nullptr);
}
VkDeviceMemory alloc(VkMemoryRequirements r, U mask){
 for(U i=0;i<mem.memoryTypeCount;i++)if((r.memoryTypeBits&(1<<i))&&(mem.memoryTypes[i].propertyFlags&mask)==mask){
 VkMemoryAllocateInfo mi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,nullptr,r.size,i};
 VkDeviceMemory h;check(vkAllocateMemory(dev,&mi,nullptr,&h));allocs.push_back(h);return h;
 }abort();
}
struct Buf{
 VkBuffer b{};VkDeviceMemory m{};U size=0;U* ptr=nullptr;
 Buf()=default;
 explicit Buf(U sz,bool host=false):size(sz){
 VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,nullptr,0,sz,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT|VK_BUFFER_USAGE_TRANSFER_SRC_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT};
 check(vkCreateBuffer(dev,&bi,nullptr,&b));buffers.push_back(b);
 VkMemoryRequirements r;vkGetBufferMemoryRequirements(dev,b,&r);
 m=alloc(r,host?VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT:VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);check(vkBindBufferMemory(dev,b,m,0));
 if(host)check(vkMapMemory(dev,m,0,sz,0,(void**)&ptr));
 }
};
VkImageSubresourceRange range{COLOR,0,1,0,1};
struct Img{
 VkImage im{};VkImageView v{},ar{};U w,h,bytes;
 Img()=default;
 Img(U x,U y,VkFormat fmt,U bpp=4,bool write=true,bool array=false):w(x),h(y),bytes(x*y*bpp){
 VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};ci.imageType=VK_IMAGE_TYPE_2D;ci.format=fmt;ci.extent={x,y,1};
 ci.mipLevels=ci.arrayLayers=1;ci.samples=VK_SAMPLE_COUNT_1_BIT;
 ci.usage=VK_IMAGE_USAGE_TRANSFER_SRC_BIT|VK_IMAGE_USAGE_TRANSFER_DST_BIT|VK_IMAGE_USAGE_SAMPLED_BIT|(write?VK_IMAGE_USAGE_STORAGE_BIT:0);
 check(vkCreateImage(dev,&ci,nullptr,&im));images.push_back(im);
 VkMemoryRequirements r;vkGetImageMemoryRequirements(dev,im,&r);check(vkBindImageMemory(dev,im,alloc(r,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),0));
 VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,nullptr,0,im,VK_IMAGE_VIEW_TYPE_2D,fmt,{},range};
 check(vkCreateImageView(dev,&vi,nullptr,&v));views.push_back(v);
 if(array){vi.viewType=VK_IMAGE_VIEW_TYPE_2D_ARRAY;check(vkCreateImageView(dev,&vi,nullptr,&ar));views.push_back(ar);}
 VkImageMemoryBarrier bar{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,nullptr,0,VK_ACCESS_MEMORY_WRITE_BIT|VK_ACCESS_MEMORY_READ_BIT,VK_IMAGE_LAYOUT_UNDEFINED,GEN,VK_QUEUE_FAMILY_IGNORED,VK_QUEUE_FAMILY_IGNORED,im,range};
 vkCmdPipelineBarrier(cmd,ALL,ALL,0,0,nullptr,0,nullptr,1,&bar);
 }
 VkBufferImageCopy region(U off=0)const{return {off,0,0,{COLOR,0,0,1},{},{w,h,1}};}
};
