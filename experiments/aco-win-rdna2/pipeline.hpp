#include "vk.hpp"
VkPipelineCache pcache{};
struct Binding {
 U idx; VkDescriptorType type; VkDescriptorImageInfo ii{}; VkDescriptorBufferInfo bi{};
};
Binding buf(U i,Buf b,bool uniform=false){return {i,uniform?VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,{},{b.b,0,b.size}};}
Binding img(U i,Img a,bool write=false,bool array=false){return {i,write?VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,{VK_NULL_HANDLE,array?a.ar:a.v,GEN}};}
struct Pass {
 VkPipeline p{};VkPipelineLayout layout{}; VkDescriptorSet set{}; V pc;
 void build(string name,vector<Binding> bind,V constants={},U wave=0){
 pc=constants;if(getenv("SOFTWARE"))wave=0;
 vector<VkDescriptorSetLayoutBinding> entries;
 for(auto &b:bind)entries.push_back({b.idx,b.type,1,CS,nullptr});
 VkDescriptorSetLayoutCreateInfo dci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,nullptr,0,U(entries.size()),entries.data()};
 VkDescriptorSetLayout d;check(vkCreateDescriptorSetLayout(dev,&dci,nullptr,&d));setlayouts.push_back(d);
 VkDescriptorSetAllocateInfo sai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,nullptr,desc,1,&d};
 check(vkAllocateDescriptorSets(dev,&sai,&set));vector<VkWriteDescriptorSet> writes;
 for(auto &b:bind)writes.push_back({VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,nullptr,set,b.idx,0,1,b.type,&b.ii,&b.bi});
 if(!getenv("NO_DISPATCH"))vkUpdateDescriptorSets(dev,writes.size(),writes.data(),0,nullptr);
 VkPushConstantRange pr{CS,0,U(pc.size()*4)};
 VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,nullptr,0,1,&d,U(!pc.empty()),&pr};
 check(vkCreatePipelineLayout(dev,&pli,nullptr,&layout));layouts.push_back(layout);
 ifstream in(name+".spv",ios::binary|ios::ate);if(!in){fprintf(stderr,"missing %s\n",name.c_str());exit(2);}
 V code(in.tellg()/4);in.seekg(0);in.read((char*)code.data(),code.size()*4);assert(in);
 VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,nullptr,0,code.size()*4,code.data()};VkShaderModule mod;
 check(vkCreateShaderModule(dev,&mi,nullptr,&mod));
 VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,nullptr,wave};
 VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};ci.flags=0;
 const bool profile=getenv("STATS") && name.find("/")!=string::npos;
 if(profile)ci.flags|=VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;
 ci.stage={VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,wave?&sg:nullptr,wave?VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT:0u,CS,mod,"main"};
 ci.layout=layout;VkPipelineCreationFeedback fb{};VkPipelineCreationFeedbackCreateInfo fi{VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO,nullptr,&fb};ci.pNext=&fi;check(vkCreateComputePipelines(dev,pcache,1,&ci,nullptr,&p));if(getenv("CACHEIN"))printf("cache %s %u\n",name.c_str(),fb.flags);pipes.push_back(p);vkDestroyShaderModule(dev,mod,nullptr);
 if(profile){
  auto fn=(PFN_vkGetPipelineExecutableStatisticsKHR)vkGetDeviceProcAddr(dev,"vkGetPipelineExecutableStatisticsKHR");
  VkPipelineExecutableInfoKHR info{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR,nullptr,p,0};
  U n=0;check(fn(dev,&info,&n,nullptr));
  vector<VkPipelineExecutableStatisticKHR> stats(n,{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR});
  check(fn(dev,&info,&n,stats.data()));
  printf("%s:",name.c_str());
  for(auto& x:stats)if(x.format==VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR)printf(" %s=%lu",x.name,x.value.u64);
  puts("");
 }
 }
 void bind()const{
 vkCmdBindPipeline(cmd,CP,p);vkCmdBindDescriptorSets(cmd,CP,layout,0,1,&set,0,nullptr);
 if(!pc.empty())vkCmdPushConstants(cmd,layout,CS,0,pc.size()*4,pc.data());
 }
};
Buf staging; U cursor;
void upload(Img a,const V& data){
 assert(a.bytes==4*data.size()&&cursor+a.bytes<=staging.size);memcpy(staging.ptr+cursor/4,data.data(),a.bytes);
 auto r=a.region(cursor);vkCmdCopyBufferToImage(cmd,staging.b,a.im,GEN,1,&r);cursor=(cursor+a.bytes+255)&~255u;
}
void upload(Buf a,const V& data){
 assert(data.size()*4==a.size&&cursor+a.size<=staging.size);memcpy(staging.ptr+cursor/4,data.data(),a.size);
 VkBufferCopy r{cursor,0,a.size};vkCmdCopyBuffer(cmd,staging.b,a.b,1,&r);cursor=(cursor+a.size+255)&~255u;
}
Buf buffer(const V& data){Buf a(data.size()*4);upload(a,data);return a;}
U f(float x){return bit_cast<U>(x);}
U half2(float x,float y){return U(bit_cast<uint16_t>((_Float16)x))|(U(bit_cast<uint16_t>((_Float16)y))<<16);}
mt19937 rng;
V weights(U count){
 V v(count/4);for(auto &a:v){for(U i=0;i<4;i++)a|=((rng()%15-7)&255u)<<(8*i);}return v;
}
U ceildiv(U a,U b){return (a+b-1)/b;}
struct Variant{U cin,cout,pool,it,ot,up,st;int lo;U lanes,oc,px,waves,bs,os,patch,tw;};
