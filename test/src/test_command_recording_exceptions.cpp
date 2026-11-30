// Copyright (c) 2026 Pyarelal Knowles, MIT License

#include <array>
#include <gtest/gtest.h>
#include <stdexcept>
#include <string_view>
#include <vko/command_recording.hpp>

namespace {

// Inject failures through the Vulkan entry points used by the real wrappers.
struct CommandDevice {
    struct Buffer {
        CommandDevice* owner = nullptr;
        bool           live  = false;
    };
    std::array<Buffer, 4> buffers{};
    int                   allocated = 0, freed = 0, ended = 0, submitted = 0, waited = 0;
    VkResult endResult = VK_SUCCESS, submitResult = VK_SUCCESS, waitResult = VK_SUCCESS;

    operator VkDevice() const {
        return reinterpret_cast<VkDevice>(const_cast<CommandDevice*>(this));
    }
    VkQueue       queue() { return reinterpret_cast<VkQueue>(this); }
    VkCommandPool pool() { return reinterpret_cast<VkCommandPool>(this); }

    static VKAPI_ATTR VkResult VKAPI_CALL allocate(VkDevice                           device,
                                                   const VkCommandBufferAllocateInfo* info,
                                                   VkCommandBuffer*                   out) {
        auto& self = *reinterpret_cast<CommandDevice*>(device);
        EXPECT_EQ(info->commandBufferCount, 1u);
        auto& buffer = self.buffers.at(static_cast<size_t>(self.allocated++));
        buffer.owner = &self;
        buffer.live  = true;
        *out         = reinterpret_cast<VkCommandBuffer>(&buffer);
        return VK_SUCCESS;
    }
    static VKAPI_ATTR void VKAPI_CALL release(VkDevice, VkCommandPool, uint32_t count,
                                              const VkCommandBuffer* commands) {
        EXPECT_EQ(count, 1u);
        auto& buffer = *reinterpret_cast<Buffer*>(*commands);
        EXPECT_TRUE(buffer.live);
        buffer.live = false;
        ++buffer.owner->freed;
    }
    static VKAPI_ATTR VkResult VKAPI_CALL begin(VkCommandBuffer, const VkCommandBufferBeginInfo*) {
        return VK_SUCCESS;
    }
    static VKAPI_ATTR VkResult VKAPI_CALL end(VkCommandBuffer command) {
        auto& self = *reinterpret_cast<Buffer*>(command)->owner;
        ++self.ended;
        return self.endResult;
    }
    static VKAPI_ATTR VkResult VKAPI_CALL submit(VkQueue queue, uint32_t, const VkSubmitInfo*,
                                                 VkFence) {
        auto& self = *reinterpret_cast<CommandDevice*>(queue);
        ++self.submitted;
        return self.submitResult;
    }
    static VKAPI_ATTR VkResult VKAPI_CALL wait(VkQueue queue) {
        auto& self = *reinterpret_cast<CommandDevice*>(queue);
        ++self.waited;
        return self.waitResult;
    }

    PFN_vkGetDeviceQueue         vkGetDeviceQueue         = nullptr;
    PFN_vkAllocateCommandBuffers vkAllocateCommandBuffers = allocate;
    PFN_vkFreeCommandBuffers     vkFreeCommandBuffers     = release;
    PFN_vkBeginCommandBuffer     vkBeginCommandBuffer     = begin;
    PFN_vkEndCommandBuffer       vkEndCommandBuffer       = end;
    PFN_vkQueueSubmit            vkQueueSubmit            = submit;
    PFN_vkQueueWaitIdle          vkQueueWaitIdle          = wait;
};

enum class Failure { End, Submit, Wait };

class ImmediateCommandBufferExceptionTest : public testing::TestWithParam<Failure> {
protected:
    CommandDevice device;

    void inject() {
        switch (GetParam()) {
        case Failure::End:
            device.endResult = VK_ERROR_DEVICE_LOST;
            break;
        case Failure::Submit:
            device.submitResult = VK_ERROR_DEVICE_LOST;
            break;
        case Failure::Wait:
            device.waitResult = VK_ERROR_DEVICE_LOST;
            break;
        }
    }

    void expectReleasedOnce() {
        EXPECT_EQ(device.allocated, 1);
        EXPECT_EQ(device.freed, 1);
        EXPECT_EQ(device.ended, 1);
        EXPECT_EQ(device.submitted, GetParam() == Failure::End ? 0 : 1);
        EXPECT_EQ(device.waited, GetParam() == Failure::Wait ? 1 : 0);
    }
};

TEST_P(ImmediateCommandBufferExceptionTest, NormalExitPropagatesVulkanFailure) {
    inject();
    EXPECT_THROW(
        { vko::simple::ImmediateCommandBuffer cmd(device, device.pool(), device.queue()); },
        vko::ResultException<VK_ERROR_DEVICE_LOST>);
    expectReleasedOnce();
}

TEST_P(ImmediateCommandBufferExceptionTest, UnwindingPreservesOriginalException) {
    inject();
    try {
        vko::simple::ImmediateCommandBuffer cmd(device, device.pool(), device.queue());
        throw std::runtime_error("original failure");
    } catch (const std::runtime_error& error) {
        EXPECT_EQ(std::string_view(error.what()), "original failure");
    }
    expectReleasedOnce();
}

TEST(ImmediateCommandBufferExceptions, NestedScopeDuringUnwindingCanReportItsOwnFailure) {
    CommandDevice device;
    device.waitResult = VK_ERROR_DEVICE_LOST;
    bool nestedCaught = false;
    struct Cleanup {
        CommandDevice& device;
        bool&          caught;
        ~Cleanup() {
            try {
                vko::simple::ImmediateCommandBuffer cmd(device, device.pool(), device.queue());
            } catch (const vko::ResultException<VK_ERROR_DEVICE_LOST>&) {
                caught = true;
            }
        }
    };
    try {
        Cleanup cleanup{device, nestedCaught};
        throw std::runtime_error("outer failure");
    } catch (const std::runtime_error& error) {
        EXPECT_EQ(std::string_view(error.what()), "outer failure");
    }
    EXPECT_TRUE(nestedCaught);
    EXPECT_EQ(device.freed, 1);
}

TEST(ImmediateCommandBufferExceptions, ExplicitSubmitAndWaitFailuresAreNotRetried) {
    for (bool waitFailure : {false, true}) {
        CommandDevice device;
        device.submitResult = waitFailure ? VK_SUCCESS : VK_ERROR_DEVICE_LOST;
        device.waitResult   = waitFailure ? VK_ERROR_DEVICE_LOST : VK_SUCCESS;
        {
            vko::simple::ImmediateCommandBuffer cmd(device, device.pool(), device.queue());
            EXPECT_THROW(cmd.submit(), vko::ResultException<VK_ERROR_DEVICE_LOST>);
            EXPECT_NO_THROW(cmd.submit());
        }
        EXPECT_EQ(device.ended, 1);
        EXPECT_EQ(device.submitted, 1);
        EXPECT_EQ(device.waited, waitFailure ? 1 : 0);
        EXPECT_EQ(device.freed, 1);
    }
}

TEST(ImmediateCommandBufferExceptions, ExplicitEndFailureIsNotRetriedByDestruction) {
    CommandDevice device;
    device.endResult = VK_ERROR_DEVICE_LOST;
    EXPECT_NO_THROW({
        vko::simple::ImmediateCommandBuffer cmd(device, device.pool(), device.queue());
        EXPECT_THROW(cmd.submit(), vko::ResultException<VK_ERROR_DEVICE_LOST>);
    });
    EXPECT_EQ(device.ended, 1);
    EXPECT_EQ(device.submitted, 0);
    EXPECT_EQ(device.waited, 0);
    EXPECT_EQ(device.freed, 1);
}

TEST(ImmediateCommandBufferExceptions, SuccessfulSubmissionIsNotRepeatedByDestruction) {
    CommandDevice device;
    {
        vko::simple::ImmediateCommandBuffer cmd(device, device.pool(), device.queue());
        cmd.submit();
    }
    EXPECT_EQ(device.ended, 1);
    EXPECT_EQ(device.submitted, 1);
    EXPECT_EQ(device.waited, 1);
    EXPECT_EQ(device.freed, 1);
}

TEST(ImmediateCommandBufferExceptions, MoveAssignmentPropagatesDestinationCleanupFailure) {
    CommandDevice device;
    {
        vko::simple::ImmediateCommandBuffer destination(device, device.pool(), device.queue());
        vko::simple::ImmediateCommandBuffer source(device, device.pool(), device.queue());
        device.submitResult = VK_ERROR_DEVICE_LOST;
        EXPECT_THROW(destination = std::move(source), vko::ResultException<VK_ERROR_DEVICE_LOST>);
        // The source still owns its recording when cleaning up the destination failed.
        device.submitResult = VK_SUCCESS;
    }
    EXPECT_EQ(device.ended, 2);
    EXPECT_EQ(device.submitted, 2);
    EXPECT_EQ(device.waited, 1);
    EXPECT_EQ(device.freed, 2);
}

INSTANTIATE_TEST_SUITE_P(VulkanFailures, ImmediateCommandBufferExceptionTest,
                         testing::Values(Failure::End, Failure::Submit, Failure::Wait));

} // namespace
