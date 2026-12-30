// Single-dispatch differential harness. Refuse devices other than software Vulkan.
#include <vulkan/vulkan.h>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>
#include <stdexcept>
#define VK(call) do { if ((call)!=VK_SUCCESS) throw std::runtime_error(#call); } while (0)
static std::vector<uint32_t> words(const char* path){
    std::ifstream in(path,std::ios::binary|std::ios::ate);
    auto n=in.tellg();
    if(n<=0 || n%4)throw std::runtime_error(path);
    std::vector<uint32_t> v(n/4);
    in.seekg(0);
    if(!in.read(reinterpret_cast<char*>(v.data()),n))throw std::runtime_error(path);
    return v;
}
int main(int argc,char** argv){
    if(argc!=4)return 1;
    auto code=words(argv[1]),input=words(argv[2]),expected=words(argv[3]);
    if(input.size()!=38*513+37 || input.size()!=expected.size())return 2;
    size_t bytes=input.size()*4;
    VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    VkInstance instance;
    VK(vkCreateInstance(&ci,nullptr,&instance));
    VkPhysicalDevice gpu;
    uint32_t n=1;
    VK(vkEnumeratePhysicalDevices(instance,&n,&gpu));
    if(n!=1)return 3;
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(gpu,&props);
    if(props.deviceType!=VK_PHYSICAL_DEVICE_TYPE_CPU)return 4;
    vkGetPhysicalDeviceQueueFamilyProperties(gpu,&n,nullptr);
    std::vector<VkQueueFamilyProperties> families(n);
    vkGetPhysicalDeviceQueueFamilyProperties(gpu,&n,families.data());
    uint32_t family=0;
    while(family<n && !(families[family].queueFlags&VK_QUEUE_COMPUTE_BIT))family++;
    if(family==n)return 5;
    float priority=1;
    VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,nullptr,0,family,1,&priority};
    VkDeviceCreateInfo devInfo{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,nullptr,0,1,&q};
    VkDevice dev;
    VK(vkCreateDevice(gpu,&devInfo,nullptr,&dev));
    VkQueue queue;
    vkGetDeviceQueue(dev,family,0,&queue);
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,nullptr,0,bytes,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT};
    VkBuffer buf;
    VK(vkCreateBuffer(dev,&bi,nullptr,&buf));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(dev,buf,&req);
    VkPhysicalDeviceMemoryProperties mem;
    vkGetPhysicalDeviceMemoryProperties(gpu,&mem);
    constexpr auto flags=VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t t=0;
    while(t<mem.memoryTypeCount && (!(req.memoryTypeBits&(1u<<t)) ||
          (mem.memoryTypes[t].propertyFlags&flags)!=flags))t++;
    if(t==mem.memoryTypeCount)return 6;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,nullptr,req.size,t};
    VkDeviceMemory allocation;
    VK(vkAllocateMemory(dev,&ai,nullptr,&allocation));
    VK(vkBindBufferMemory(dev,buf,allocation,0));
    void* mapped;
    VK(vkMapMemory(dev,allocation,0,bytes,0,&mapped));
    memcpy(mapped,input.data(),bytes);

    constexpr auto storage=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    VkDescriptorSetLayoutBinding binding{0,storage,1,VK_SHADER_STAGE_COMPUTE_BIT};
    VkDescriptorSetLayoutCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,nullptr,0,1,&binding};
    VkDescriptorSetLayout layout;
    VK(vkCreateDescriptorSetLayout(dev,&info,nullptr,&layout));
    VkDescriptorPoolSize size{storage,1};
    VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,nullptr,0,1,1,&size};
    VkDescriptorPool pool;
    VK(vkCreateDescriptorPool(dev,&poolInfo,nullptr,&pool));
    VkDescriptorSetAllocateInfo setInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,nullptr,pool,1,&layout};
    VkDescriptorSet set;
    VK(vkAllocateDescriptorSets(dev,&setInfo,&set));
    VkDescriptorBufferInfo slice{buf,0,bytes};
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,nullptr,set,0,0,1,storage,nullptr,&slice};
    vkUpdateDescriptorSets(dev,1,&write,0,nullptr);

    VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,nullptr,0,code.size()*4,code.data()};
    VkShaderModule shader;
    VK(vkCreateShaderModule(dev,&sm,nullptr,&shader));
    VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,nullptr,0,1,&layout};
    VkPipelineLayout pl;
    VK(vkCreatePipelineLayout(dev,&li,nullptr,&pl));
    VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,nullptr,0,
                                         VK_SHADER_STAGE_COMPUTE_BIT,shader,"main"};
    VkComputePipelineCreateInfo pi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,nullptr,0,stage,pl};
    VkPipeline pipeline;
    VK(vkCreateComputePipelines(dev,VK_NULL_HANDLE,1,&pi,nullptr,&pipeline));

    VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,nullptr,0,family};
    VkCommandPool cp;
    VK(vkCreateCommandPool(dev,&cpi,nullptr,&cp));
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,nullptr,cp,VK_COMMAND_BUFFER_LEVEL_PRIMARY,1};
    VkCommandBuffer commands;
    VK(vkAllocateCommandBuffers(dev,&cai,&commands));
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    VK(vkBeginCommandBuffer(commands,&begin));
    vkCmdBindPipeline(commands,VK_PIPELINE_BIND_POINT_COMPUTE,pipeline);
    vkCmdBindDescriptorSets(commands,VK_PIPELINE_BIND_POINT_COMPUTE,pl,0,1,&set,0,nullptr);
    vkCmdDispatch(commands,37,1,1);
    VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER,nullptr,VK_ACCESS_SHADER_WRITE_BIT,VK_ACCESS_HOST_READ_BIT};
    vkCmdPipelineBarrier(commands,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,1,&barrier,0,nullptr,0,nullptr);
    VK(vkEndCommandBuffer(commands));
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO,nullptr,0,nullptr,nullptr,1,&commands};
    VK(vkQueueSubmit(queue,1,&submit,VK_NULL_HANDLE));
    VK(vkQueueWaitIdle(queue));
    bool same=!memcmp(mapped,expected.data(),bytes);
    vkUnmapMemory(dev,allocation);
    vkDestroyCommandPool(dev,cp,nullptr);
    vkDestroyPipeline(dev,pipeline,nullptr);
    vkDestroyPipelineLayout(dev,pl,nullptr);
    vkDestroyShaderModule(dev,shader,nullptr);
    vkDestroyDescriptorPool(dev,pool,nullptr);
    vkDestroyDescriptorSetLayout(dev,layout,nullptr);
    vkDestroyBuffer(dev,buf,nullptr);
    vkFreeMemory(dev,allocation,nullptr);
    vkDestroyDevice(dev,nullptr);
    vkDestroyInstance(instance,nullptr);
    if(!same)return 7;
    printf("PASS software Vulkan %s 37x513 exact output and inputs\n",props.deviceName);
}
