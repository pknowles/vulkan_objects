// Copyright (c) 2026 Pyarelal Knowles, MIT License

#include <algorithm>
#include <cstdint>
#include <gtest/gtest.h>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <test_context_fixtures.hpp>
#include <type_traits>
#include <utility>
#include <vko/shortcuts.hpp>
#include <vko/staging_memory.hpp>

namespace {

constexpr size_t downloadSize = 64;

uint32_t sourceValue(size_t index) { return 100u + static_cast<uint32_t>(index); }

struct ConsumerFailure : std::runtime_error {
    explicit ConsumerFailure(int marker_)
        : std::runtime_error("download consumer failed")
        , marker(marker_) {}
    int marker;
};

struct ConsumerTrace {
    int  failOnCall = 1;
    int  calls      = 0;
    bool fail       = true;
    int  marker     = 17;
};

struct DownloadConsumer {
    std::shared_ptr<ConsumerTrace> trace;

    void operator()(VkDeviceSize offset, std::span<const uint32_t> input,
                    std::span<uint32_t> output) const {
        ++trace->calls;
        EXPECT_FALSE(input.empty());
        EXPECT_EQ(input.front(), sourceValue(static_cast<size_t>(offset)));
        // Leave partially written output when throwing: get() must not later
        // mistake this for a completed download.
        output.front() = input.front();
        if (trace->fail && trace->calls == trace->failOnCall)
            throw ConsumerFailure(trace->marker);
        std::ranges::copy(input, output.begin());
    }

    void operator()(VkDeviceSize offset, std::span<const uint32_t> input) const {
        ++trace->calls;
        EXPECT_FALSE(input.empty());
        EXPECT_EQ(input.front(), sourceValue(static_cast<size_t>(offset)));
        if (trace->fail && trace->calls == trace->failOnCall)
            throw ConsumerFailure(trace->marker);
    }
};

using SourceBuffer = vko::BoundBuffer<uint32_t>;

template <bool Transform, class Stream>
auto startDownload(Stream& stream, const vko::Device& device, const SourceBuffer& buffer,
                   const std::shared_ptr<ConsumerTrace>& trace) {
    if constexpr (Transform)
        return vko::download<uint32_t>(stream, device, vko::BufferSpan(buffer),
                                       DownloadConsumer{trace});
    else
        return vko::downloadForEach(stream, device, vko::BufferSpan(buffer),
                                    DownloadConsumer{trace});
}

template <class Pool>
class DownloadConsumerExceptionTest : public UnitTestFixture {
protected:
    using Stream = vko::StagingStream<Pool>;
    template <bool Transform>
    using Future =
        decltype(startDownload<Transform>(std::declval<Stream&>(),
                                          std::declval<const vko::Device&>(),
                                          std::declval<const SourceBuffer&>(),
                                          std::declval<const std::shared_ptr<ConsumerTrace>&>()));

    Pool makePool() {
        if constexpr (std::is_same_v<Pool, vko::DedicatedStagingPool<vko::Device>>)
            return Pool(ctx->device, ctx->allocator);
        else
            return Pool(ctx->device, ctx->allocator, /*minPools=*/1, /*maxPools=*/3,
                        /*poolSize=*/1 << 16);
    }

    SourceBuffer makeBuffer(size_t size = downloadSize) {
        return SourceBuffer(ctx->device, size,
                            VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, ctx->allocator);
    }

    void seed(Stream& stream, SourceBuffer& buffer) {
        vko::upload(stream, ctx->device, vko::BufferSpan(buffer),
                    [](VkDeviceSize offset, auto mapped) {
                        for (size_t i = 0; i < mapped.size(); ++i)
                            mapped[i] = sourceValue(static_cast<size_t>(offset) + i);
                    });
        vko::cmdMemoryBarrier(ctx->device, stream.commandBuffer(),
                              {VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT},
                              {VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT});
        stream.submit();
        stream.wait();
    }

    template <class Fn>
    void expectConsumerFailure(Fn&& fn, int marker) {
        try {
            std::forward<Fn>(fn)();
            ADD_FAILURE() << "The download consumer exception was swallowed";
        } catch (const ConsumerFailure& error) {
            EXPECT_EQ(error.marker, marker);
            EXPECT_STREQ(error.what(), "download consumer failed");
        } catch (const std::exception& error) {
            ADD_FAILURE() << "The original consumer exception was replaced: " << error.what();
        }
    }

    template <bool Transform, class Download>
    void evaluate(Download& future) {
        if constexpr (Transform)
            std::ignore = future.get(ctx->device);
        else
            future.wait(ctx->device);
    }

    void expectStreamUsable(Stream& stream, const SourceBuffer& buffer) {
        auto healthy = vko::download(stream, ctx->device, vko::BufferSpan(buffer));
        stream.submit();
        const auto& result = healthy.get(ctx->device);
        ASSERT_EQ(result.size(), downloadSize);
        for (size_t i = 0; i < result.size(); ++i)
            EXPECT_EQ(result[i], sourceValue(i));
        stream.wait();
        EXPECT_EQ(stream.size(), 0u);
    }

    template <bool Transform>
    void exceptionFromFuture() {
        vko::TimelineQueue queue(ctx->device, ctx->queueFamilyIndex, 0);
        auto               buffer = makeBuffer();
        Stream             stream(queue, makePool());
        seed(stream, buffer);
        auto trace  = std::make_shared<ConsumerTrace>();
        auto future = startDownload<Transform>(stream, ctx->device, buffer, trace);
        stream.submit();

        expectConsumerFailure([&] { evaluate<Transform>(future); }, trace->marker);
        EXPECT_EQ(trace->calls, 1);
        EXPECT_THROW(evaluate<Transform>(future), vko::TimelineSubmitCancel);
        // Cleanup must neither retry the consumer nor retain the failed mapping.
        EXPECT_NO_THROW(stream.wait());
        EXPECT_EQ(stream.size(), 0u);
        expectStreamUsable(stream, buffer);
        EXPECT_EQ(trace->calls, 1);
    }

    template <bool Transform>
    void exceptionFromBatchProcessing() {
        vko::TimelineQueue queue(ctx->device, ctx->queueFamilyIndex, 0);
        auto               buffer = makeBuffer();
        Stream             stream(queue, makePool());
        seed(stream, buffer);
        auto trace  = std::make_shared<ConsumerTrace>();
        auto future = startDownload<Transform>(stream, ctx->device, buffer, trace);
        stream.submit();

        expectConsumerFailure([&] { stream.wait(); }, trace->marker);
        EXPECT_EQ(trace->calls, 1);
        EXPECT_THROW(evaluate<Transform>(future), vko::TimelineSubmitCancel);
        EXPECT_NO_THROW(stream.wait());
        EXPECT_EQ(stream.size(), 0u);
        expectStreamUsable(stream, buffer);
        EXPECT_EQ(trace->calls, 1);
    }

    template <bool Transform>
    void batchDestructionCancelsRemainingDownload() {
        vko::TimelineQueue queue(ctx->device, ctx->queueFamilyIndex, 0);
        auto               buffer         = makeBuffer();
        auto               failingTrace   = std::make_shared<ConsumerTrace>();
        auto               remainingTrace = std::make_shared<ConsumerTrace>();
        remainingTrace->fail              = false;

        // Keep the second future alive after its batch and buffers are destroyed.
        // The first consumer aborts normal processing; remaining promises must
        // abandon their mappings without running those consumers.
        auto remaining = [&] {
            Stream stream(queue, makePool());
            seed(stream, buffer);
            auto failing = startDownload<Transform>(stream, ctx->device, buffer, failingTrace);
            auto pending = startDownload<Transform>(stream, ctx->device, buffer, remainingTrace);
            stream.submit();
            return pending;
        }();

        EXPECT_EQ(failingTrace->calls, 1);
        EXPECT_EQ(remainingTrace->calls, 0);
        EXPECT_THROW(evaluate<Transform>(remaining), vko::TimelineSubmitCancel);
        // Destruction of 'remaining' must be safe too: its shared state must
        // no longer contain mappings into the destroyed staging allocations.
    }

    template <bool Transform>
    void exceptionPartwayThroughDownload() {
        constexpr size_t   poolSize = 1 << 16;
        vko::TimelineQueue queue(ctx->device, ctx->queueFamilyIndex, 0);
        auto               buffer = makeBuffer(3 * poolSize / sizeof(uint32_t));
        Stream             stream(queue, Pool(ctx->device, ctx->allocator, /*minPools=*/1,
                                              /*maxPools=*/4, poolSize));
        seed(stream, buffer);
        auto trace        = std::make_shared<ConsumerTrace>();
        trace->failOnCall = 2;
        auto future       = startDownload<Transform>(stream, ctx->device, buffer, trace);
        stream.submit();

        expectConsumerFailure([&] { evaluate<Transform>(future); }, trace->marker);
        EXPECT_EQ(trace->calls, 2);
        // The unprocessed tail still owns mappings, but the failed download
        // must release them without invoking its consumer again.
        EXPECT_NO_THROW(stream.wait());
        EXPECT_EQ(trace->calls, 2);
        EXPECT_EQ(stream.size(), 0u);
        EXPECT_THROW(evaluate<Transform>(future), vko::TimelineSubmitCancel);
    }

    template <bool Transform>
    void consumerFailureDuringUnwinding() {
        struct OriginalFailure {};
        vko::TimelineQueue               queue(ctx->device, ctx->queueFamilyIndex, 0);
        auto                             buffer = makeBuffer();
        auto                             trace  = std::make_shared<ConsumerTrace>();
        std::optional<Future<Transform>> future;
        bool                             originalCaught = false;

        try {
            Stream stream(queue, makePool());
            seed(stream, buffer);
            future.emplace(startDownload<Transform>(stream, ctx->device, buffer, trace));
            stream.submit();
            throw OriginalFailure{};
        } catch (const OriginalFailure&) {
            originalCaught = true;
        }

        EXPECT_TRUE(originalCaught);
        EXPECT_EQ(trace->calls, 1);
        ASSERT_TRUE(future.has_value());
        EXPECT_THROW(evaluate<Transform>(*future), vko::TimelineSubmitCancel);
        future.reset();
    }

    template <bool Transform>
    void deviceLossDuringDestruction() {
        for (bool unwinding : {false, true}) {
            vko::TimelineQueue queue(ctx->device, ctx->queueFamilyIndex, 0);
            auto               buffer = makeBuffer();
            auto               trace  = std::make_shared<ConsumerTrace>();
            trace->fail               = false;
            std::optional<Future<Transform>> future;
            struct RestoreWait {
                vko::Device&         device;
                PFN_vkWaitSemaphores original;
                ~RestoreWait() { device.vkWaitSemaphores = original; }
            } restore{ctx->device, ctx->device.vkWaitSemaphores};
            static int failedWaits;
            failedWaits         = 0;
            bool originalCaught = false;
            try {
                Stream stream(queue, makePool());
                seed(stream, buffer);
                future.emplace(startDownload<Transform>(stream, ctx->device, buffer, trace));
                stream.submit();
                // Complete real GPU work before simulating a failed cleanup wait.
                vko::check(ctx->device.vkQueueWaitIdle(queue));
                ctx->device.vkWaitSemaphores = [](VkDevice, const VkSemaphoreWaitInfo*,
                                                  uint64_t) -> VkResult {
                    ++failedWaits;
                    return VK_ERROR_DEVICE_LOST;
                };
                if (unwinding)
                    throw std::runtime_error("original failure");
            } catch (const std::runtime_error& error) {
                originalCaught = true;
                EXPECT_STREQ(error.what(), "original failure");
            }
            EXPECT_EQ(originalCaught, unwinding);
            EXPECT_GT(failedWaits, 0);
            EXPECT_EQ(trace->calls, 0);
            ASSERT_TRUE(future.has_value());
            EXPECT_THROW(evaluate<Transform>(*future), vko::TimelineSubmitCancel);
            future.reset();
        }
    }
};

using DownloadPoolTypes = ::testing::Types<vko::DedicatedStagingPool<vko::Device>,
                                           vko::vma::RecyclingStagingPool<vko::Device>>;
TYPED_TEST_SUITE(DownloadConsumerExceptionTest, DownloadPoolTypes);

TYPED_TEST(DownloadConsumerExceptionTest, TransformExceptionFromGet) {
    this->template exceptionFromFuture<true>();
}

TYPED_TEST(DownloadConsumerExceptionTest, ForEachExceptionFromWait) {
    this->template exceptionFromFuture<false>();
}

TYPED_TEST(DownloadConsumerExceptionTest, TransformExceptionFromBatchProcessing) {
    this->template exceptionFromBatchProcessing<true>();
}

TYPED_TEST(DownloadConsumerExceptionTest, ForEachExceptionFromBatchProcessing) {
    this->template exceptionFromBatchProcessing<false>();
}

TYPED_TEST(DownloadConsumerExceptionTest, TransformBatchDestructionCancelsRemainingDownload) {
    this->template batchDestructionCancelsRemainingDownload<true>();
}

TYPED_TEST(DownloadConsumerExceptionTest, ForEachBatchDestructionCancelsRemainingDownload) {
    this->template batchDestructionCancelsRemainingDownload<false>();
}

TYPED_TEST(DownloadConsumerExceptionTest, TransformExceptionDuringUnwinding) {
    this->template consumerFailureDuringUnwinding<true>();
}

TYPED_TEST(DownloadConsumerExceptionTest, ForEachExceptionDuringUnwinding) {
    this->template consumerFailureDuringUnwinding<false>();
}

TYPED_TEST(DownloadConsumerExceptionTest, TransformDeviceLossDuringDestruction) {
    this->template deviceLossDuringDestruction<true>();
}

TYPED_TEST(DownloadConsumerExceptionTest, ForEachDeviceLossDuringDestruction) {
    this->template deviceLossDuringDestruction<false>();
}

// Dedicated staging allocates a complete download in one chunk. Exercise a
// failing middle chunk using the bounded recycling pool.
using DownloadConsumerChunkExceptionTest =
    DownloadConsumerExceptionTest<vko::vma::RecyclingStagingPool<vko::Device>>;

TEST_F(DownloadConsumerChunkExceptionTest, TransformExceptionInMiddleChunk) {
    this->template exceptionPartwayThroughDownload<true>();
}

TEST_F(DownloadConsumerChunkExceptionTest, ForEachExceptionInMiddleChunk) {
    this->template exceptionPartwayThroughDownload<false>();
}

} // namespace
