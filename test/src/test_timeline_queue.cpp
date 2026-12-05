// Copyright (c) 2025 Pyarelal Knowles, MIT License

// TODO: switch to TimelineQueue
#define VULKAN_OBJECTS_ENABLE_FOOTGUNS

#include <chrono>
#include <gtest/gtest.h>
#include <stdexcept>
#include <test_context_fixtures.hpp>
#include <vector>
#include <vko/timeline_queue.hpp>

TEST_F(UnitTestFixture, TimelineQueue_BasicConstruction) {
    vko::SerialTimelineQueue queue(ctx->device, ctx->queueFamilyIndex, 0);

    // Test accessor methods
    EXPECT_EQ(queue.familyIndex(), ctx->queueFamilyIndex);
    EXPECT_EQ(queue.deviceIndex(), 0u);
    EXPECT_NE(static_cast<VkQueue>(queue), VK_NULL_HANDLE);
    EXPECT_NE(queue.ptr(), nullptr);

    vko::check(ctx->device.vkQueueWaitIdle(queue));
}

TEST_F(UnitTestFixture, TimelineQueue_NextSubmitSemaphore) {
    vko::SerialTimelineQueue queue(ctx->device, ctx->queueFamilyIndex, 0, 100);

    // Get the next semaphore value before submitting
    vko::SemaphoreValue nextValue = queue.nextSubmitSemaphore();

    // The value should not be set yet (hasValue should return false)
    EXPECT_FALSE(nextValue.hasValue());
}

TEST_F(UnitTestFixture, TimelineQueue_SimpleSubmit) {
    vko::SerialTimelineQueue queue(ctx->device, ctx->queueFamilyIndex, 0);
    vko::CommandPool         commandPool = ctx->createCommandPool();

    // Test the raw submit API - record and end command buffer manually
    vko::simple::RecordingCommandBuffer recording = ctx->beginRecording(commandPool);
    vko::CommandBuffer                  cmdBuffer = std::move(recording).end();

    // Submit using the queue's .submit() method
    queue.submit(ctx->device, std::initializer_list<VkSemaphoreSubmitInfo>{}, cmdBuffer,
                 VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);

    // Wait for completion
    vko::check(ctx->device.vkQueueWaitIdle(queue));
}

TEST_F(UnitTestFixture, TimelineQueue_MultipleSubmissions) {
    vko::SerialTimelineQueue queue(ctx->device, ctx->queueFamilyIndex, 0);
    vko::CommandPool         commandPool = ctx->createCommandPool();

    // Submit multiple command buffers
    constexpr int                   numSubmissions = 5;
    std::vector<vko::CommandBuffer> commandBuffers;
    commandBuffers.reserve(numSubmissions);
    for (int i = 0; i < numSubmissions; ++i) {
        commandBuffers.push_back(ctx->beginRecording(commandPool).end());
        queue.submit(ctx->device, std::initializer_list<VkSemaphoreSubmitInfo>{},
                     commandBuffers.back(), VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
    }

    // Wait for all to complete
    vko::check(ctx->device.vkQueueWaitIdle(queue));
}

TEST_F(UnitTestFixture, SemaphoreValue_AlreadySignalled) {
    auto signalled = vko::SemaphoreValue::makeSignalled();

    // Should already be ready without any GPU work
    EXPECT_TRUE(signalled.isSignaled(ctx->device));
}

TEST_F(UnitTestFixture, SemaphoreValue_WaitOnSubmission) {
    vko::SerialTimelineQueue queue(ctx->device, ctx->queueFamilyIndex, 0);
    vko::CommandPool         commandPool = ctx->createCommandPool();

    // Get the semaphore value for the next submission
    vko::SemaphoreValue nextValue = queue.nextSubmitSemaphore();
    EXPECT_FALSE(nextValue.hasValue()); // Not submitted yet

    // Submit a command buffer
    vko::CommandBuffer cmdBuffer = ctx->beginRecording(commandPool).end();
    queue.submit(ctx->device, std::initializer_list<VkSemaphoreSubmitInfo>{}, cmdBuffer,
                 VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);

    // Now the value should be set
    EXPECT_TRUE(nextValue.hasValue());

    // Wait for it
    nextValue.wait(ctx->device);

    // Should be signaled now
    EXPECT_TRUE(nextValue.isSignaled(ctx->device));
}

TEST_F(UnitTestFixture, SemaphoreValue_WaitFor) {
    vko::SerialTimelineQueue queue(ctx->device, ctx->queueFamilyIndex, 0);
    vko::CommandPool         commandPool = ctx->createCommandPool();

    vko::SemaphoreValue nextValue = queue.nextSubmitSemaphore();
    vko::CommandBuffer  cmdBuffer = ctx->beginRecording(commandPool).end();
    queue.submit(ctx->device, std::initializer_list<VkSemaphoreSubmitInfo>{}, cmdBuffer,
                 VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);

    // WaitFor with a reasonable timeout should succeed for simple empty commands
    EXPECT_TRUE(nextValue.waitFor(ctx->device, std::chrono::seconds(5)));
}

TEST_F(UnitTestFixture, SemaphoreValue_WaitUntil) {
    vko::SerialTimelineQueue queue(ctx->device, ctx->queueFamilyIndex, 0);
    vko::CommandPool         commandPool = ctx->createCommandPool();

    vko::SemaphoreValue nextValue = queue.nextSubmitSemaphore();
    vko::CommandBuffer  cmdBuffer = ctx->beginRecording(commandPool).end();
    queue.submit(ctx->device, std::initializer_list<VkSemaphoreSubmitInfo>{}, cmdBuffer,
                 VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);

    // WaitUntil with future deadline should succeed
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    EXPECT_TRUE(nextValue.waitUntil(ctx->device, deadline));
}

TEST_F(UnitTestFixture, SemaphoreValue_WaitSemaphoreInfo) {
    vko::SerialTimelineQueue queue(ctx->device, ctx->queueFamilyIndex, 0);
    vko::CommandPool         commandPool = ctx->createCommandPool();

    vko::SemaphoreValue nextValue = queue.nextSubmitSemaphore();
    vko::CommandBuffer  cmdBuffer = ctx->beginRecording(commandPool).end();
    queue.submit(ctx->device, std::initializer_list<VkSemaphoreSubmitInfo>{}, cmdBuffer,
                 VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);

    // Get a VkSemaphoreSubmitInfo for waiting on this value
    VkSemaphoreSubmitInfo waitInfo =
        nextValue.waitSemaphoreInfo(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 1);
    EXPECT_EQ(waitInfo.sType, VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO);
    EXPECT_NE(waitInfo.semaphore, VK_NULL_HANDLE);
    EXPECT_GT(waitInfo.value, 0u);
    EXPECT_EQ(waitInfo.stageMask, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
    EXPECT_EQ(waitInfo.deviceIndex, 1u);

    // Wait to complete
    nextValue.wait(ctx->device);
}

TEST_F(UnitTestFixture, TimelineQueue_SubmitWithDependency) {
    vko::SerialTimelineQueue queue(ctx->device, ctx->queueFamilyIndex, 0);
    vko::CommandPool         commandPool = ctx->createCommandPool();

    // First submission
    vko::SemaphoreValue firstValue = queue.nextSubmitSemaphore();
    vko::CommandBuffer  cmdBuffer1 = ctx->beginRecording(commandPool).end();
    queue.submit(ctx->device, std::initializer_list<VkSemaphoreSubmitInfo>{}, cmdBuffer1,
                 VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);

    // Second submission that waits on the first
    VkSemaphoreSubmitInfo waitInfo =
        firstValue.waitSemaphoreInfo(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
    vko::SemaphoreValue secondValue = queue.nextSubmitSemaphore();
    vko::CommandBuffer  cmdBuffer2  = ctx->beginRecording(commandPool).end();
    queue.submit(ctx->device, std::initializer_list<VkSemaphoreSubmitInfo>{waitInfo}, cmdBuffer2,
                 VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);

    // Wait for the second one, which implies the first also completed
    secondValue.wait(ctx->device);
    EXPECT_TRUE(firstValue.isSignaled(ctx->device));
    EXPECT_TRUE(secondValue.isSignaled(ctx->device));
}

TEST_F(UnitTestFixture, SemaphoreValue_PendingSubmissionTimesOut) {
    vko::TimelineQueue queue(ctx->device, ctx->queueFamilyIndex, 0);
    auto               promise = queue.submitPromise();
    auto               value   = promise.futureValue();

    EXPECT_FALSE(value.hasValue());
    EXPECT_FALSE(value.isSignaled(ctx->device));
    EXPECT_FALSE(value.ready(ctx->device));
    EXPECT_FALSE(value.waitFor(ctx->device, std::chrono::milliseconds(1)));
    EXPECT_FALSE(value.waitUntil(ctx->device, std::chrono::steady_clock::now()));
}

TEST_F(UnitTestFixture, SemaphoreValue_CancellationPropagatesFromWaitsAndPolling) {
    vko::TimelineQueue queue(ctx->device, ctx->queueFamilyIndex, 0);
    auto               value = [&] {
        auto promise = queue.submitPromise();
        return promise.futureValue();
    }();

    EXPECT_THROW(std::ignore = value.hasValue(), vko::TimelineSubmitCancel);
    EXPECT_THROW(std::ignore = value.isSignaled(ctx->device), vko::TimelineSubmitCancel);
    EXPECT_THROW(std::ignore = value.ready(ctx->device), vko::TimelineSubmitCancel);
    EXPECT_THROW(value.wait(ctx->device), vko::TimelineSubmitCancel);
    EXPECT_THROW(std::ignore = value.waitFor(ctx->device, std::chrono::seconds(0)),
                 vko::TimelineSubmitCancel);
    EXPECT_THROW(std::ignore = value.waitFor(ctx->device, std::chrono::seconds(1)),
                 vko::TimelineSubmitCancel);
    EXPECT_THROW(std::ignore = value.waitUntil(ctx->device, std::chrono::steady_clock::now()),
                 vko::TimelineSubmitCancel);
    EXPECT_THROW(std::ignore = value.value(), vko::TimelineSubmitCancel);
    EXPECT_THROW(std::ignore = value.waitSemaphoreInfo(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT),
                 vko::TimelineSubmitCancel);
}

TEST_F(UnitTestFixture, SemaphoreValue_KnownValueIsNotGpuCompletion) {
    vko::TimelineSemaphore semaphore(ctx->device, 0);
    vko::SubmitPromise     promise(semaphore);
    auto                   value = promise.futureValue();
    promise.setValue(1);

    EXPECT_TRUE(value.hasValue());
    EXPECT_FALSE(value.isSignaled(ctx->device));
    EXPECT_FALSE(value.waitFor(ctx->device, std::chrono::milliseconds(1)));
    EXPECT_FALSE(value.waitUntil(ctx->device, std::chrono::steady_clock::now()));

    VkSemaphoreSignalInfo signal{.sType     = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO,
                                 .pNext     = nullptr,
                                 .semaphore = semaphore,
                                 .value     = 1};
    vko::check(ctx->device.vkSignalSemaphore(ctx->device, &signal));
    EXPECT_TRUE(
        value.waitUntil(ctx->device, std::chrono::steady_clock::now() + std::chrono::seconds(1)));
    EXPECT_TRUE(value.isSignaled(ctx->device));
    EXPECT_TRUE(value.ready(ctx->device));
    EXPECT_TRUE(value.waitFor(ctx->device, std::chrono::seconds(0)));
    EXPECT_NO_THROW(value.wait(ctx->device));
}

TEST_F(UnitTestFixture, TimelineQueue_PublishesValueAfterSuccessfulSubmission) {
    vko::TimelineQueue queue(ctx->device, ctx->queueFamilyIndex, 0);
    auto               promise = queue.submitPromise();
    auto               value   = promise.futureValue();
    queue.withNextTimelineInfo(std::move(promise), VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                               [&](VkQueue rawQueue, VkSemaphoreSubmitInfo signal) {
                                   EXPECT_FALSE(value.hasValue());
                                   vko::submit(ctx->device, rawQueue, {}, {}, {signal});
                                   EXPECT_FALSE(value.hasValue());
                               });
    EXPECT_TRUE(value.hasValue());
    value.wait(ctx->device);
}

TEST_F(UnitTestFixture, TimelineQueue_FailedSubmissionDoesNotPublishValue) {
    vko::TimelineQueue queue(ctx->device, ctx->queueFamilyIndex, 0);
    auto               value = [&] {
        auto promise = queue.submitPromise();
        auto pending = promise.futureValue();
        EXPECT_THROW(queue.withNextTimelineInfo(std::move(promise),
                                                VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                                [](VkQueue, VkSemaphoreSubmitInfo) {
                                                    throw std::runtime_error("submission failed");
                                                }),
                     std::runtime_error);
        EXPECT_FALSE(pending.hasValue());
        return pending;
    }();
    EXPECT_THROW(std::ignore = value.hasValue(), vko::TimelineSubmitCancel);
    EXPECT_THROW(value.wait(ctx->device), vko::TimelineSubmitCancel);
}

TEST_F(UnitTestFixture, CompletionQueue_PollingCancellationDoesNotReplayConsumedPrefix) {
    vko::TimelineQueue queue(ctx->device, ctx->queueFamilyIndex, 0);
    auto               cancelled = [&] {
        auto promise = queue.submitPromise();
        return promise.futureValue();
    }();
    vko::CompletionQueue<int> completion;
    completion.push_back(1, vko::SemaphoreValue::makeSignalled());
    completion.push_back(2, cancelled);
    int calls = 0;
    for (int attempt = 0; attempt < 2; ++attempt) {
        EXPECT_THROW(completion.consumeReady(ctx->device,
                                             [&](int& entry) {
                                                 EXPECT_EQ(entry, 1);
                                                 ++calls;
                                             }),
                     vko::TimelineSubmitCancel);
        EXPECT_EQ(completion.size(), 1u);
        EXPECT_EQ(calls, 1);
    }
}

TEST_F(UnitTestFixture, CompletionQueue_CallbackFailureRetainsOnlyUnconsumedEntries) {
    for (bool blocking : {false, true}) {
        vko::CompletionQueue<int> completion;
        completion.push_back(1, vko::SemaphoreValue::makeSignalled());
        completion.push_back(2, vko::SemaphoreValue::makeSignalled());
        completion.push_back(3, vko::SemaphoreValue::makeSignalled());
        std::vector<int> calls;
        auto             failSecond = [&](int& entry) {
            calls.push_back(entry);
            if (entry == 2)
                throw std::runtime_error("consumer failed");
        };
        if (blocking)
            EXPECT_THROW(completion.waitAndConsume(ctx->device, failSecond), std::runtime_error);
        else
            EXPECT_THROW(completion.consumeReady(ctx->device, failSecond), std::runtime_error);
        EXPECT_EQ(completion.size(), 2u);
        EXPECT_EQ(calls, (std::vector<int>{1, 2}));
        calls.clear();
        completion.waitAndConsume(ctx->device, [&](int& entry) { calls.push_back(entry); });
        EXPECT_EQ(calls, (std::vector<int>{2, 3}));
        EXPECT_TRUE(completion.empty());
    }
}

TEST_F(UnitTestFixture, CompletionQueue_PendingSubmissionKeepsEntryWithoutCallingConsumer) {
    vko::TimelineQueue        queue(ctx->device, ctx->queueFamilyIndex, 0);
    auto                      promise = queue.submitPromise();
    vko::CompletionQueue<int> completion;
    completion.push_back(1, promise.futureValue());
    EXPECT_EQ(completion.consumeReady(ctx->device, [](int&) { ADD_FAILURE(); }), 0u);
    EXPECT_EQ(completion.size(), 1u);
}

TEST_F(UnitTestFixture, CompletionQueue_FalseCallbackRetainsStoppingEntry) {
    vko::CompletionQueue<int> completion;
    completion.push_back(1, vko::SemaphoreValue::makeSignalled());
    completion.push_back(2, vko::SemaphoreValue::makeSignalled());
    EXPECT_EQ(completion.consumeReady(ctx->device, [](int& entry) { return entry == 1; }), 1u);
    EXPECT_EQ(completion.size(), 1u);
    EXPECT_EQ(completion.consumeReady(ctx->device,
                                      [](int& entry) {
                                          EXPECT_EQ(entry, 2);
                                          return true;
                                      }),
              1u);
    EXPECT_TRUE(completion.empty());
}
