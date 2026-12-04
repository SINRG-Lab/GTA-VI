using System.IO;
using NUnit.Framework;

namespace Vs4d.Quest.Tests
{
    public sealed class NevoQuestTests
    {
        [Test]
        public void ReRFEntropyDecodesEachEightByEightSliceInRasterOrder()
        {
            // One brick, 13 channels. Each slice has delta-DC +1 then EOB.
            // The DC predictor continues across the eight slices within a channel.
            using var channelStream = new MemoryStream();
            using var channel = new BinaryWriter(channelStream);
            channel.Write(new byte[] { 255, 216, 255, 196, 0, 38 });
            foreach (byte table in new byte[] { 0, 16 })
            {
                channel.Write(table);
                channel.Write((byte)1);
                channel.Write(new byte[15]);
                channel.Write((byte)(table == 0 ? 1 : 0));
            }
            channel.Write(new byte[] { 255, 218, 0, 2, 0x49, 0x24, 0x92 });
            byte[] scan = channelStream.ToArray();
            using var stream = new MemoryStream();
            using var writer = new BinaryWriter(stream);
            foreach (int value in new[] { 0x31465252, 0, 8, 8, 8, 1 }) writer.Write(value);
            writer.Write((byte)128);
            for (int c = 0; c < 13; c++)
            {
                writer.Write((byte)99);
                writer.Write(scan.Length);
                writer.Write(scan);
            }
            byte[] payload = stream.ToArray();
            var decoded = RerfFrame.Decode(payload, 0, payload.Length, 0, new[] { 8, 8, 8 });
            for (int c = 0; c < 13; c++)
                for (int slice = 0; slice < 8; slice++)
                    Assert.AreEqual(slice + 1, decoded.Coefficients[c * 256 + slice * 32]);
            Assert.Throws<EndOfStreamException>(() =>
                RerfFrame.Decode(payload, 0, payload.Length - 1, 0, new[] { 8, 8, 8 }));
        }

        [Test]
        public void NevoIsAnExplicitOfflinePipelineButNotATcpBaseline()
        {
            var config = new QuestClientConfig { pipeline = "NeVo" };
            Assert.AreEqual("nevo", config.NormalizedPipeline);
            Assert.IsTrue(config.IsNeVo);
            Assert.IsTrue(config.IsOfflineVisualBaseline);
            Assert.IsTrue(config.IsBaseline);
            Assert.IsFalse(config.IsTcpBaseline);
        }

        [Test]
        public void NevoCatalogCannotExceedTheOfflineFrameLimit()
        {
            var catalog = new NevoCatalog
            {
                format = "vs4d-nevo-quest", version = 2, offlineOnly = true,
                fps = 30, frameCount = 31, evaluationFrameLimit = 30, viewCount = 8,
                objects = new[] { new NevoCatalogObject
                {
                    position = new[] { 0f, 1f, 2f }, size = new[] { 1f, 2f },
                    frames = new NevoCatalogFrame[31],
                } },
            };
            Assert.Throws<InvalidDataException>(() => NevoQuestPlayer.ValidateCatalog(catalog));
        }

        [Test]
        public void NevoSupportsSixtyFrameCatalogLimit()
        {
            Assert.AreEqual(60, NevoQuestPlayer.MaximumEvaluationFrames);
        }

        [Test]
        public void NevoRejectsMissingWorldPlacement()
        {
            var catalog = new NevoCatalog
            {
                format = "vs4d-nevo-quest", version = 2, offlineOnly = true,
                fps = 30, frameCount = 30, evaluationFrameLimit = 30, viewCount = 8,
                objects = new[] { new NevoCatalogObject
                {
                    position = new float[0], size = new[] { 1f, 2f },
                    frames = new NevoCatalogFrame[30],
                } },
            };
            Assert.Throws<InvalidDataException>(() => NevoQuestPlayer.ValidateCatalog(catalog));
        }

        [Test]
        public void NevoSelectsNearestYawAroundTheObject()
        {
            var center = new UnityEngine.Vector3(4f, 1f, 10f);
            Assert.AreEqual(0, NevoQuestPlayer.SelectView(
                new UnityEngine.Vector3(4f, 2f, 12f), center, 8));
            Assert.AreEqual(2, NevoQuestPlayer.SelectView(
                new UnityEngine.Vector3(2f, 2f, 10f), center, 8));
            Assert.AreEqual(4, NevoQuestPlayer.SelectView(
                new UnityEngine.Vector3(4f, 2f, 8f), center, 8));
            Assert.AreEqual(6, NevoQuestPlayer.SelectView(
                new UnityEngine.Vector3(6f, 2f, 10f), center, 8));
        }
    }
}
