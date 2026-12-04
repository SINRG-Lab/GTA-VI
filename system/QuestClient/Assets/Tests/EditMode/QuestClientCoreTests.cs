using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Threading.Tasks;
using Newtonsoft.Json.Linq;
using NUnit.Framework;
using UnityEngine;

namespace Vs4d.Quest.Tests
{
    public sealed class QuestClientCoreTests
    {
        [Test]
        public void QuestionnaireExposesTheEightStoredArtifactChoices()
        {
            CollectionAssert.AreEqual(new[]
            {
                "surface_geometry_degradation",
                "missing_parts",
                "quality_flicker",
                "freezing",
                "mixed_quality_parts",
                "client_low_fps",
                "view_dependent_degradation",
                "none",
            }, QuestQuestionnairePanel.ArtifactOptions.Select(option => option.id));
        }

        [Test]
        public void QuestionnaireLimitsArtifactsToTheTwoMostSevereChoices()
        {
            var selected = new HashSet<string>();
            Assert.AreEqual(2, QuestQuestionnairePanel.MaximumArtifactSelections);
            Assert.IsTrue(QuestQuestionnairePanel.TryToggleArtifactSelection(
                selected, "freezing"));
            Assert.IsTrue(QuestQuestionnairePanel.TryToggleArtifactSelection(
                selected, "missing_parts"));
            Assert.IsFalse(QuestQuestionnairePanel.TryToggleArtifactSelection(
                selected, "quality_flicker"));
            CollectionAssert.AreEquivalent(
                new[] { "freezing", "missing_parts" }, selected);

            Assert.IsTrue(QuestQuestionnairePanel.TryToggleArtifactSelection(
                selected, "freezing"));
            Assert.IsTrue(QuestQuestionnairePanel.TryToggleArtifactSelection(
                selected, "quality_flicker"));
            CollectionAssert.AreEquivalent(
                new[] { "missing_parts", "quality_flicker" }, selected);

            Assert.IsTrue(QuestQuestionnairePanel.TryToggleArtifactSelection(
                selected, "none"));
            CollectionAssert.AreEqual(new[] { "none" }, selected);
            Assert.IsTrue(QuestQuestionnairePanel.TryToggleArtifactSelection(
                selected, "none"));
            CollectionAssert.AreEqual(new[] { "none" }, selected);
        }

        [Test]
        public void StudyEndsOnlyAfterTheDeclaredFinalTrial()
        {
            Assert.IsFalse(StreamingController.IsFinalStudyTrial(12, 0));
            Assert.IsFalse(StreamingController.IsFinalStudyTrial(11, 12));
            Assert.IsTrue(StreamingController.IsFinalStudyTrial(12, 12));
        }

        [Test]
        public void StartupUsesGtaviBeforeLaunchAndForUnlabelledUmaLayouts()
        {
            Assert.IsTrue(StartupEnvironment.UsesGtaviPreviews(null, null));
            Assert.IsTrue(StartupEnvironment.UsesGtaviPreviews("", new string[0]));
            Assert.IsTrue(StartupEnvironment.UsesGtaviPreviews("Scene 1", new[] { "UMA0", "UMA2" }));
            Assert.IsTrue(StartupEnvironment.UsesGtaviPreviews("", new[] { "UMA4_offstage" }));
            Assert.IsTrue(StartupEnvironment.UsesGtaviPreviews("GTA-VI 10 objects", null));
            Assert.IsFalse(StartupEnvironment.UsesGtaviPreviews("Scene 1", new[] { "UMA0", "thomas" }));
            Assert.IsFalse(StartupEnvironment.UsesGtaviPreviews("ORBIT", new[] { "UMA0" }));
        }

        [Test]
        public void StartupAssetsUseCurrentTexturedUmaObjPreviews()
        {
            Assert.IsTrue(StartupEnvironment.HasPreviewFor("basketball"));
            CollectionAssert.Contains(
                StartupEnvironment.RequiredAssetFiles, "outdoor_music_stage_venue.glb");
            CollectionAssert.DoesNotContain(StartupEnvironment.RequiredAssetFiles, "000900.ply");
            CollectionAssert.DoesNotContain(StartupEnvironment.RequiredAssetFiles, "003900.ply");
            CollectionAssert.DoesNotContain(StartupEnvironment.RequiredAssetFiles, "004900.ply");
            foreach (var filename in new[]
                     {
                         "UMA2_003900.obj", "UMA2_003900.png",
                         "UMA3_004900.obj", "UMA3_004900.png",
                         "UMA4_000900.obj", "UMA4_000900.png",
                     })
                CollectionAssert.Contains(StartupEnvironment.RequiredAssetFiles, filename);
        }

        [Test]
        public void BandwidthEstimatorReportsHttpTransferRate()
        {
            var estimator = new BandwidthEstimator(5);
            estimator.DownloadStarted(1_000);
            estimator.BytesDelivered(42_500_000); // 340 Mbit
            estimator.DownloadFinished(2_000, 2_000);
            Assert.AreEqual(340, estimator.EstimatedMbps, 0.001);
        }

        [Test]
        public void SaturatedSegmentGoodputCorrectsAnOptimisticBulkProbe()
        {
            var estimator = new BandwidthEstimator(5);
            estimator.Seed(323);
            // 82 MB requested for a 2 s segment, delivered in 4.2 s: the media
            // link sustains ~156 Mbps, not the idle-probe 323 Mbps. One reading
            // moves partway (the harmonic mean of the probe and the sample);
            // corroboration is what finishes the correction, so that no lone
            // queue-inflated transfer can do the same thing to a healthy link.
            estimator.ObserveSegmentGoodput(82_000_000, 4_200, 2_000);
            Assert.AreEqual(210.56, estimator.EstimatedMbps, 0.05);
            estimator.ObserveSegmentGoodput(82_000_000, 4_200, 2_000);
            Assert.Less(estimator.EstimatedMbps, 200);
            Assert.Greater(estimator.EstimatedMbps, 100);
        }

        [Test]
        public void EarlySegmentGoodputIsOnlyALowerBound()
        {
            var estimator = new BandwidthEstimator(5);
            estimator.Seed(242);
            estimator.ObserveSegmentGoodput(10_000_000, 1_300, 2_000);
            Assert.AreEqual(242, estimator.EstimatedMbps, 0.001,
                "a transfer that beat its deadline never saturated the link");
        }

        [Test]
        public void MediaCanOnlyPlayInItsOwnLogicalSegment()
        {
            Assert.IsTrue(VolumetricRenderer.CanPresentSegment(46, 46));
            Assert.IsFalse(VolumetricRenderer.CanPresentSegment(47, 46),
                "a future clip must wait instead of compacting a missing interval");
            Assert.IsFalse(VolumetricRenderer.CanPresentSegment(45, 46),
                "an old clip may be held visually but must be reported frozen");
        }

        [Test]
        public void ObjectAdvanceMetricsSeparateStrictPerObjectAndWeightedRates()
        {
            var counter = new ObjectAdvanceCounter();
            counter.Observe(new Dictionary<string, bool>
            {
                ["thomas"] = true, ["basketball"] = false,
            }, new Dictionary<string, float>
            {
                ["thomas"] = 0.9f, ["basketball"] = 0.1f,
            });
            counter.Observe(new Dictionary<string, bool>
            {
                ["thomas"] = true, ["basketball"] = true,
            }, new Dictionary<string, float>
            {
                ["thomas"] = 0.9f, ["basketball"] = 0.1f,
            });

            Assert.AreEqual(1, counter.StrictAdvancedFrames);
            Assert.AreEqual(1.9, counter.WeightedAdvancedFrames, 0.0001);
            Assert.AreEqual(20, counter.PerObjectFps(0.1)["thomas"], 0.0001);
            Assert.AreEqual(10, counter.PerObjectFps(0.1)["basketball"], 0.0001);
            Assert.AreEqual(19, counter.WeightedFps(0.1), 0.0001);
        }

        [Test]
        public void AtomicBaselineHasTheSameStrictAndWeightedAdvanceRate()
        {
            var counter = new ObjectAdvanceCounter();
            counter.Observe(new Dictionary<string, bool>
            {
                ["UMA0"] = true, ["thomas"] = true, ["basketball"] = true,
            });
            counter.Observe(new Dictionary<string, bool>
            {
                ["UMA0"] = false, ["thomas"] = false, ["basketball"] = false,
            });

            Assert.AreEqual(1, counter.StrictAdvancedFrames);
            Assert.AreEqual(1, counter.WeightedAdvancedFrames, 0.0001);
            Assert.AreEqual(10, counter.WeightedFps(0.1), 0.0001);
        }

        [Test]
        public void RequestLeadDoesNotGrowDuringStartup()
        {
            Assert.AreEqual(2, StreamingController.RequestSegmentLimit(
                playbackStarted: false, presentedFrames: 0, framesPerSegment: 60,
                startupSegments: 2, totalSegments: 10));
            Assert.AreEqual(3, StreamingController.RequestSegmentLimit(
                playbackStarted: true, presentedFrames: 0, framesPerSegment: 60,
                startupSegments: 2, totalSegments: 10));
            Assert.AreEqual(4, StreamingController.RequestSegmentLimit(
                playbackStarted: true, presentedFrames: 60, framesPerSegment: 60,
                startupSegments: 2, totalSegments: 10));
            Assert.AreEqual(10, StreamingController.RequestSegmentLimit(
                playbackStarted: true, presentedFrames: 599, framesPerSegment: 60,
                startupSegments: 2, totalSegments: 10));
        }

        [Test]
        public void ZeroStartupSegmentsKeepOnlyTheCurrentUnbufferedRequest()
        {
            Assert.AreEqual(1, StreamingController.RequestSegmentLimit(
                playbackStarted: false, presentedFrames: 0, framesPerSegment: 60,
                startupSegments: 0, totalSegments: 10));
            Assert.AreEqual(1, StreamingController.RequestSegmentLimit(
                playbackStarted: true, presentedFrames: 0, framesPerSegment: 60,
                startupSegments: 0, totalSegments: 10));
            Assert.AreEqual(2, StreamingController.RequestSegmentLimit(
                playbackStarted: true, presentedFrames: 60, framesPerSegment: 60,
                startupSegments: 0, totalSegments: 10));
        }

        // System members are qualified rather than imported: this file uses
        // UnityEngine.Object unqualified, so `using System` would make `Object`
        // ambiguous (CS0104).
        static (List<double>, List<Pose6Dof>) Motion(int samples, float hz,
            System.Func<int, float> yawAt)
        {
            var times = new List<double>();
            var poses = new List<Pose6Dof>();
            for (var i = 0; i < samples; i++)
            {
                times.Add(i / (double)hz);
                poses.Add(new Pose6Dof { Yaw = yawAt(i) });
            }
            return (times, poses);
        }

        [Test]
        public void UndampedPredictionIsTheThingBeingTunedAwayFrom()
        {
            // Damping 0 must hold exactly, and damping 1 must leave the fit alone,
            // because the tuner scores every candidate through Shrink.
            var last = new Pose6Dof { Yaw = 10f, X = 1f };
            var predicted = new Pose6Dof { Yaw = 40f, X = 2f };
            Assert.AreEqual(10f, ViewportPredictor.Shrink(last, predicted, 0f).Yaw, 0.001f);
            Assert.AreEqual(1f, ViewportPredictor.Shrink(last, predicted, 0f).X, 0.001f);
            Assert.AreEqual(40f, ViewportPredictor.Shrink(last, predicted, 1f).Yaw, 0.001f);
            Assert.AreEqual(25f, ViewportPredictor.Shrink(last, predicted, 0.5f).Yaw, 0.001f);
            // Shrinking takes the short way round the wrap, not the long way.
            var nearWrap = ViewportPredictor.Shrink(
                new Pose6Dof { Yaw = 170f }, new Pose6Dof { Yaw = -170f }, 0.5f);
            Assert.AreEqual(180f, Mathf.Abs(nearWrap.Yaw), 0.001f);
        }

        [Test]
        public void SteadyRotationTunesTowardTrustingTheFit()
        {
            // 60 deg/s sustained: extrapolation is exactly right here, so the
            // tuner should pick a high damping and beat holding by a wide margin.
            var (times, poses) = Motion(200, 36f, i => 60f * i / 36f);
            Assert.IsTrue(ViewportPredictorTuner.TrySelect(times, poses, 0.5f, out var r));
            Assert.Greater(r.Damping, 0.7f, "sustained motion is worth extrapolating");
            Assert.Less(r.YawMaeDegrees, r.HoldYawMaeDegrees,
                "must not choose a setting worse than holding");
            Assert.Greater(r.GainOverHoldPercent, 50f);
        }

        [Test]
        public void AStillUserHoldsInsteadOfExtrapolating()
        {
            var (times, poses) = Motion(200, 36f, _ => 12f);
            Assert.IsFalse(ViewportPredictorTuner.TrySelect(times, poses, 0.5f, out var r),
                "no motion means no evidence for a damping above zero");
            Assert.AreEqual(0f, r.Damping, 0.001f);
        }

        [Test]
        public void BurstyMotionThatStopsPicksPartialDamping()
        {
            // The shape real head motion has: turn for ~0.4 s, then settle. Full
            // extrapolation overshoots every stop, holding misses every turn.
            var (times, poses) = Motion(400, 36f, i =>
            {
                var cycle = i % 36;             // 1 s period
                var burst = System.Math.Min(cycle, 14); // rotate over the first ~0.4 s
                return 30f * (i / 36) + 2f * burst;
            });
            Assert.IsTrue(ViewportPredictorTuner.TrySelect(times, poses, 0.5f, out var r));
            Assert.LessOrEqual(r.YawMaeDegrees, r.HoldYawMaeDegrees,
                "tuning must never land on a setting worse than holding");
            CollectionAssert.Contains(ViewportPredictorTuner.CandidateDampings, r.Damping);
            CollectionAssert.Contains(ViewportPredictorTuner.CandidateWindows, r.WindowSeconds);
        }

        [Test]
        public void TooLittleHistoryDoesNotTune()
        {
            var (times, poses) = Motion(10, 36f, i => 60f * i / 36f);
            Assert.IsFalse(ViewportPredictorTuner.TrySelect(times, poses, 0.5f, out _),
                "a couple of hundred milliseconds cannot fit a per-user setting");
        }

        [Test]
        public void TunerCollectsLookAroundHistoryPastThePredictorWindow()
        {
            // The predictor trims to its rolling window; the tuner must not, or
            // there would be nothing to fit longer candidate windows against.
            var tuner = new ViewportPredictorTuner();
            for (var i = 0; i < 500; i++)
                tuner.Add(i / 36.0, new Pose6Dof { Yaw = 60f * i / 36f });
            Assert.AreEqual(500, tuner.SampleCount);
        }

        [Test]
        public void RequestBudgetLeavesHeadroomForBufferRecovery()
        {
            var budget = StreamingController.RequestBudgetMbps(200, 0.85f);
            Assert.AreEqual(170, budget, 0.001);
            Assert.Less(budget, 200,
                "selecting the full estimate leaves no time to rebuild buffer level");
        }

        [Test]
        public void RequestBudgetIsSharedWithInflightSegments()
        {
            Assert.AreEqual(170,
                StreamingController.RequestBudgetMbps(200, 0.85f, 0), 0.001);
            Assert.AreEqual(85,
                StreamingController.RequestBudgetMbps(200, 0.85f, 1), 0.001);
            Assert.AreEqual(170f / 3f,
                StreamingController.RequestBudgetMbps(200, 0.85f, 2), 0.001);
        }

        [Test]
        public void NegativeInflightCountCannotIncreaseRequestBudget()
        {
            Assert.AreEqual(170,
                StreamingController.RequestBudgetMbps(200, 0.85f, -1), 0.001);
        }

        [Test]
        public void BulkProbeSeedsBandwidthBeforeMediaSamples()
        {
            var estimator = new BandwidthEstimator(5);
            estimator.Seed(340);
            Assert.AreEqual(340, estimator.EstimatedMbps, 0.001);
        }

        [Test]
        public void FastSmallTransferCannotCollapseBulkProbeCapacity()
        {
            var estimator = new BandwidthEstimator(5);
            estimator.Seed(242);
            estimator.DownloadStarted(1_000);
            estimator.BytesDelivered(2_000_000);
            estimator.DownloadFinished(1_300, 2_000); // 53.3 Mbps lower bound
            Assert.AreEqual(242, estimator.EstimatedMbps, 0.001);
        }

        [Test]
        public void OverlappingTransfersMeasureTheWholeBusyPeriod()
        {
            var estimator = new BandwidthEstimator(5);
            estimator.DownloadStarted(1_000);
            estimator.BytesDelivered(50_000_000);
            estimator.DownloadStarted(1_500);
            estimator.BytesDelivered(50_000_000);
            estimator.DownloadFinished(2_000, 2_000);
            // 100 Mbit over the 1 s of busy period elapsed so far. Short of an
            // interval, so it is a lower bound and may only raise.
            Assert.AreEqual(800, estimator.EstimatedMbps, 0.001);
            estimator.DownloadFinished(3_000, 2_000);
            // Same bytes, whole 2 s period: the aggregate rate of the shared
            // link, not either transfer's own slice of it.
            Assert.AreEqual(400, estimator.EstimatedMbps, 0.001);
        }

        [Test]
        public void CongestionSampleLandsWhileAnotherTransferIsStillActive()
        {
            // The reason segment transfers overrun is that the link is slower
            // than the request, and by then the next segment has already
            // started. Waiting for the busy period to drain therefore threw
            // away every sample that carried the signal: on the 2026-08-17 run
            // eight consecutive overrunning segments moved the estimate 0 Mbps.
            var estimator = new BandwidthEstimator(5);
            estimator.Seed(240);
            estimator.DownloadStarted(0);
            estimator.BytesDelivered(30_000_000);
            estimator.DownloadStarted(2_000); // this segment overran its interval
            estimator.BytesDelivered(15_000_000);
            estimator.DownloadFinished(3_000, 2_000); // the next one is still running
            Assert.AreEqual(160, estimator.EstimatedMbps, 0.05,
                "an overrunning transfer must be able to lower the estimate");
        }

        [Test]
        public void OneUncorroboratedSampleCannotSetTheEstimate()
        {
            var estimator = new BandwidthEstimator(5);
            estimator.Seed(200);
            estimator.ObserveSegmentGoodput(62_500_000, 2_500, 2_000); // 200 Mbps
            Assert.AreEqual(200, estimator.EstimatedMbps, 0.001);
            // A transfer queued behind an oversized one reads far below the link.
            // Alone it only pulls the harmonic mean; it does not become policy.
            estimator.ObserveSegmentGoodput(15_625_000, 2_500, 2_000); // 50 Mbps
            Assert.AreEqual(100, estimator.EstimatedMbps, 0.05);
            // Corroborated, it is followed in full.
            estimator.ObserveSegmentGoodput(15_625_000, 2_500, 2_000);
            Assert.AreEqual(50, estimator.EstimatedMbps, 0.05);
        }

        [Test]
        public void SustainedDropIsTrackedWithinTwoSamples()
        {
            // Trace-driven runs (quest-trace-player) step the link hard, so
            // requiring corroboration must not become a rate limit on descent.
            var estimator = new BandwidthEstimator(5);
            estimator.Seed(200);
            estimator.ObserveSegmentGoodput(6_250_000, 2_500, 2_000); // 20 Mbps
            estimator.ObserveSegmentGoodput(6_250_000, 2_500, 2_000);
            Assert.AreEqual(20, estimator.EstimatedMbps, 0.5,
                "a real cliff has to be tracked, not ramped down to");
        }

        [Test]
        public void LateSaturatedTransferCanReduceBulkProbeEstimate()
        {
            var estimator = new BandwidthEstimator(5);
            estimator.Seed(340);
            estimator.DownloadStarted(1_000);
            estimator.BytesDelivered(20_000_000);
            estimator.DownloadFinished(5_000, 2_000); // 40 Mbps and late
            Assert.AreEqual(71.58, estimator.EstimatedMbps, 0.05);
            estimator.DownloadStarted(6_000);
            estimator.BytesDelivered(20_000_000);
            estimator.DownloadFinished(10_000, 2_000);
            Assert.AreEqual(40, estimator.EstimatedMbps, 0.05);
        }

        [Test]
        public void CameraAndGeometryUseTheirNativeUnits()
        {
            var config = new QuestClientConfig();
            Assert.IsTrue(config.fullBandwidthMode);
            Assert.AreEqual(340f, config.initialBandwidthMbps);
            Assert.AreEqual(0.001f, config.worldScale, 0.000001f,
                "camera calibration translations are millimetres");
            Assert.AreEqual(1f, config.geometryScale, 0.000001f,
                "ORBIT Draco and preview OBJ vertices are already metres");
            Assert.IsTrue(config.viewportTraceEnabled);
            Assert.IsTrue(config.orbitViewCullingEnabled);
            Assert.AreEqual(20f, config.orbitCullMaxDistanceMetres, 0.0001f);
            Assert.IsTrue(VolumetricRenderer.IsPlausibleStreamBounds(
                new Vector3(0.7f, 1.8f, 0.5f)));
            Assert.IsFalse(VolumetricRenderer.IsPlausibleStreamBounds(
                new Vector3(0.0007f, 0.0018f, 0.0005f)));
        }

        [Test]
        public void PipelineSelectionPreservesMeshAndAcceptsPointBaselines()
        {
            Assert.AreEqual("mesh", QuestClientConfig.NormalizePipeline(null));
            Assert.AreEqual("metastream", QuestClientConfig.NormalizePipeline(" MetaStream "));
            Assert.AreEqual("deltastream", QuestClientConfig.NormalizePipeline("DELTASTREAM"));
            Assert.AreEqual("vivo", QuestClientConfig.NormalizePipeline("ViVo"));
            Assert.AreEqual("nava", QuestClientConfig.NormalizePipeline("NAVA"));
            Assert.AreEqual("livo", QuestClientConfig.NormalizePipeline("LiVo"));
            Assert.Throws<System.ArgumentException>(() => QuestClientConfig.NormalizePipeline("partial"));
        }

        [Test]
        public void BaselineRejectsReusingItsTcpPortForHttp()
        {
            var config = new QuestClientConfig
            {
                pipeline = "vivo", serverUrl = "http://192.0.2.1:12345",
                baselineHost = "192.0.2.1", baselinePort = 12345
            };
            Assert.IsTrue(config.HttpUsesBaselineEndpoint);
            config.serverUrl = "http://192.0.2.1:3000";
            Assert.IsFalse(config.HttpUsesBaselineEndpoint);
        }

        [Test]
        public void ServerLaunchProfileSelectsVivoAndMediaEndpoint()
        {
            var config = new QuestClientConfig { pipeline = "mesh" };
            config.ApplyServerLaunchProfile(new QuestLaunchProfile
            {
                pipeline = "vivo",
                baselineHost = "10.0.0.7",
                baselinePort = 12345,
                baselineAbrBandwidthMbps = 300,
                baselineTileCatalog = "/data/catalog.json",
                maxBaselineReceiveBufferBytes = 512 * 1024 * 1024,
                fullBandwidthMode = false,
                source = "quest-launch.json"
            });
            Assert.AreEqual("vivo", config.NormalizedPipeline);
            Assert.AreEqual("10.0.0.7", config.baselineHost);
            Assert.AreEqual(12345, config.baselinePort);
            Assert.AreEqual(300, config.baselineAbrBandwidthMbps);
            Assert.AreEqual("/data/catalog.json", config.baselineTileCatalog);
            Assert.IsFalse(config.fullBandwidthMode);
            StringAssert.Contains("server launch", config.Provenance);
        }

        [Test]
        public void ServerLaunchProfileCarriesStudySceneAndReadiness()
        {
            var config = new QuestClientConfig();
            config.ApplyServerLaunchProfile(new QuestLaunchProfile
            {
                pipeline = "mesh",
                scene = "6 objects",
                sceneObjects = new[] { "UMA0", "thomas", "basketball", "UMA1", "UMA2", "dancer" },
                skybox = "Moonlit Golf",
                studyTrial = "2B",
                studyMethod = "B",
                studyReady = false,
            });

            Assert.AreEqual("6 objects", config.scene);
            CollectionAssert.AreEqual(new[]
            {
                "UMA0", "thomas", "basketball", "UMA1", "UMA2", "dancer"
            }, config.sceneObjects);
            Assert.AreEqual("Moonlit Golf", config.skybox);
            Assert.AreEqual("2B", config.studyTrial);
            Assert.AreEqual("B", config.studyMethod);
            Assert.IsFalse(config.studyReady);
        }

        [Test]
        public void ServerLaunchProfileCarriesOfflineBenchmarkTrajectory()
        {
            var config = new QuestClientConfig();
            config.ApplyServerLaunchProfile(new QuestLaunchProfile
            {
                pipeline = "mesh",
                offlineBenchmarkMode = true,
                offlineTrajectoryBroadcastId = "offline-trajectory-p00-network1-scene-three",
            });
            Assert.IsTrue(config.offlineBenchmarkMode);
            Assert.AreEqual("offline-trajectory-p00-network1-scene-three",
                config.offlineTrajectoryBroadcastId);
        }

        [Test]
        public void ServerLaunchProfileCarriesVisualBaselineStreamingMode()
        {
            var config = new QuestClientConfig();
            config.ApplyServerLaunchProfile(new QuestLaunchProfile
            {
                pipeline = "vega",
                baselineHost = "127.0.0.1",
                baselinePort = 12346,
                offlineBenchmarkMode = true,
                visualBaselineStreamingMode = true,
                plannedDurationSeconds = 20,
            });
            Assert.IsTrue(config.visualBaselineStreamingMode);
            Assert.AreEqual(20, config.plannedDurationSeconds);
        }

        [Test]
        public void OfflineTrajectoryInterpolatesInPlaybackTime()
        {
            var trajectory = new OfflineViewpointTrajectory(new OfflineTrajectoryPayload
            {
                schemaVersion = 1,
                sourceBroadcastId = "capture",
                samples = new[]
                {
                    new double[] { 5, 0, 1, 2, 10, 0, 0 },
                    new double[] { 7, 2, 3, 4, 30, 0, 0 },
                },
            });
            var middle = trajectory.Sample(1);
            Assert.AreEqual(1, middle.X, 0.001f);
            Assert.AreEqual(2, middle.Y, 0.001f);
            Assert.AreEqual(3, middle.Z, 0.001f);
            Assert.AreEqual(20, middle.Yaw, 0.01f);
            Assert.AreEqual("capture", trajectory.SourceBroadcastId);
        }

        [Test]
        public void OfflineTrajectoryUsesFinalEpochAfterPlaybackTimeRestarts()
        {
            var trajectory = new OfflineViewpointTrajectory(new OfflineTrajectoryPayload
            {
                schemaVersion = 1,
                sourceBroadcastId = "capture",
                samples = new[]
                {
                    new double[] { 18.7, 99, 0, 0, 0, 0, 0 },
                    new double[] { 19.9, 99, 0, 0, 0, 0, 0 },
                    new double[] { 0.01, 1, 0, 0, 0, 0, 0 },
                    new double[] { 1.01, 3, 0, 0, 0, 0, 0 },
                },
            });
            Assert.AreEqual(2, trajectory.Count);
            Assert.AreEqual(1, trajectory.Sample(0).X, 0.001f);
            Assert.AreEqual(2, trajectory.Sample(0.5).X, 0.001f);
        }

        [Test]
        public void ServerLaunchProfileCanSwitchBaselineBackToMesh()
        {
            var config = new QuestClientConfig
            {
                pipeline = "vivo", fullBandwidthMode = true
            };
            config.ApplyServerLaunchProfile(new QuestLaunchProfile
            {
                pipeline = "mesh", fullBandwidthMode = false,
                source = "quest-launch.json"
            });
            Assert.AreEqual("mesh", config.NormalizedPipeline);
            Assert.IsFalse(config.IsBaseline);
            Assert.IsFalse(config.fullBandwidthMode);
        }

        [Test]
        public void ServerLaunchProfileEnablesGroundTruthBandwidthOnlyForMesh()
        {
            var config = new QuestClientConfig();
            config.ApplyServerLaunchProfile(new QuestLaunchProfile
            {
                pipeline = "mesh", groundTruthBandwidthMode = true,
            });
            Assert.IsTrue(config.groundTruthBandwidthMode);
            Assert.Throws<System.ArgumentException>(() =>
                config.ApplyServerLaunchProfile(new QuestLaunchProfile
                {
                    pipeline = "nava", groundTruthBandwidthMode = true,
                }));
        }

        [Test]
        public void ServerLaunchProfileControlsMeshViewpointPolicy()
        {
            var config = new QuestClientConfig
            {
                viewportPredictionEnabled = true,
                orbitViewCullingEnabled = true,
            };
            config.ApplyServerLaunchProfile(new QuestLaunchProfile
            {
                pipeline = "mesh",
                viewportPredictionEnabled = false,
                viewportHistoryWindowSec = 0.75f,
                viewportPredictionWindowSec = 0.2f,
                viewportSampleRateHz = 24f,
                viewportTraceEnabled = true,
                orbitViewCullingEnabled = false,
                orbitCullMaxDistanceMetres = 18f,
                orbitCullFovMarginDegrees = 8f,
            });

            Assert.IsFalse(config.viewportPredictionEnabled);
            Assert.AreEqual(0.75f, config.viewportHistoryWindowSec, 0.0001f);
            Assert.AreEqual(0.2f, config.viewportPredictionWindowSec, 0.0001f);
            Assert.AreEqual(24f, config.viewportSampleRateHz, 0.0001f);
            Assert.IsTrue(config.viewportTraceEnabled);
            Assert.IsFalse(config.orbitViewCullingEnabled);
            Assert.AreEqual(18f, config.orbitCullMaxDistanceMetres, 0.0001f);
            Assert.AreEqual(8f, config.orbitCullFovMarginDegrees, 0.0001f);
        }

        [Test]
        public void BaselineProtocolParsesPortableBigEndianConnection()
        {
            var payload = new byte[]
            {
                (byte)'V', (byte)'4', (byte)'D', (byte)'S', 0, 1, 1, 0,
                2, 0, 32, 0, 32, 0, 30, 0, 1, 0, 16, 0, 0, 0, 0,
            };
            var header = BaselineProtocol.ParseConnection(payload);
            Assert.AreEqual(BaselineMode.DeltaStream, header.Mode);
            Assert.AreEqual(32, header.Width);
            Assert.AreEqual(30, header.FpsNumerator);
            Assert.AreEqual(0, header.Objects.Length);
        }

        [Test]
        public void BaselineProtocolBoundsLengthAndSupportsFragmentedReads()
        {
            var framed = new byte[] { 0, 0, 0, 4, 1, 2, 3, 4 };
            using var stream = new ThreeByteReadStream(framed);
            CollectionAssert.AreEqual(new byte[] { 1, 2, 3, 4 },
                BaselineProtocol.ReadMessage(stream, 16, out var payloadTicks));
            Assert.GreaterOrEqual(payloadTicks, 0);
            Assert.Throws<InvalidDataException>(() => BaselineProtocol.ReadMessage(
                new MemoryStream(new byte[] { 0, 0, 1, 0 }), 16));
        }

        [Test]
        public void BaselineProtocolParsesLivoMediaSegment()
        {
            var payload = new byte[]
            {
                0x56,0x34,0x44,0x53, 0,1,4,1,
                0,0,0,0,0,0,0,7, 0,0,0,0,0,0,0,100,
                0,0,0,0,0,0,0,200, 0,0,0,30, 0,2, 0,1,
                0,3, 4, 0,0,0,30, 0,2, 0,0,0,1, 0,0,0,1, 0xaa,0xbb
            };
            var segment = BaselineProtocol.ParseLivoSegment(payload);
            Assert.AreEqual(7, segment.SegmentId);
            Assert.AreEqual(30, segment.MasterStartFrame);
            Assert.AreEqual(2, segment.FrameCount);
            Assert.AreEqual(3, segment.Records[0].ObjectId);
            Assert.AreEqual(4, segment.Records[0].RepresentationId);
            CollectionAssert.AreEqual(new byte[] { 0xaa }, segment.Records[0].Color);
            CollectionAssert.AreEqual(new byte[] { 0xbb }, segment.Records[0].Depth);
        }

        [Test]
        public void LivoFeedbackCarriesCompleteHeadsetFrustum()
        {
            var packet = BaselineProtocol.Feedback(1, 30, 0,
                new Vector3(1, 2, 3), Vector3.forward, 100, null,
                Vector3.up, 90, 1.25f, 0.1f, 100);
            Assert.AreEqual(84, packet.Length);
            Assert.AreEqual(1, packet[11], "feedback common-header flags");
        }

        [TestCase(0, 0, 600)]
        [TestCase(8000, 0, 360)]
        [TestCase(0, 2000, 540)]
        [TestCase(25000, 0, 0)]
        public void WallClockSessionChargesStartupAndHolds(int startupMs, int stallMs, int expectedAdvances)
        {
            const double start = 12345;
            var window = new SessionWindow(start, 20, 30);
            var quality = new BaselineFreezeCounter();
            for (int ms = 0; ms < 20000; ms += 5)
            {
                if (ms < startupMs) continue;
                int due = window.DueForCallback(start + ms, quality);
                if (due > 0) quality.Observe(ms < 10000 || ms >= 10000 + stallMs, 1d / 30, due);
            }
            Assert.IsTrue(window.Expired(start + 20000));
            Assert.AreEqual(0, window.DueForCallback(start + 20000, quality));
            window.Close(quality);
            window.Close(quality);
            Assert.AreEqual(600, quality.PresentedFrames);
            Assert.AreEqual(600 - expectedAdvances, quality.RepeatedFrames);
            Assert.AreEqual((600 - expectedAdvances) / 30d, quality.FreezeSeconds, 1e-8);
        }

        [Test]
        public void LateRenderCallbackCannotRecoverExpiredSlots()
        {
            var window = new SessionWindow(0, 20, 30);
            var quality = new BaselineFreezeCounter();
            quality.Observe(true, 1d / 30, window.DueForCallback(0, quality));
            quality.Observe(true, 1d / 30, window.DueForCallback(1000, quality));
            Assert.AreEqual(0, window.DueForCallback(20500, quality));
            window.Close(quality);
            Assert.AreEqual(598, quality.RepeatedFrames);
        }

        [Test]
        public void BaselineFreezeAccountingDistinguishesAdvancesAndRepeats()
        {
            var freezes = new BaselineFreezeCounter();
            Assert.IsFalse(freezes.Observe(true, 1.0 / 30));
            Assert.IsTrue(freezes.Observe(false, 1.0 / 30));
            Assert.AreEqual(0.5, freezes.FreezeRatio, 0.0001);
            Assert.AreEqual(1.0 / 30, freezes.FreezeSeconds, 0.0001);
            freezes.Reset();
            Assert.AreEqual(0, freezes.PresentedFrames);
        }

        [Test]
        public void PresentationAccountingTurnsMissedUnityTicksIntoHeldSlots()
        {
            var freezes = new BaselineFreezeCounter();
            Assert.IsTrue(freezes.Observe(true, 1.0 / 30, 3));
            Assert.AreEqual(3, freezes.PresentedFrames);
            Assert.AreEqual(2, freezes.RepeatedFrames);
            Assert.AreEqual(2.0 / 30, freezes.FreezeSeconds, 0.0001);
            Assert.IsFalse(freezes.Observe(true, 1.0 / 30));
            Assert.AreEqual(4, freezes.PresentedFrames);
            Assert.AreEqual(0.5, freezes.FreezeRatio, 0.0001);
        }

        [Test]
        public void ViVoClientAbrGloballyLowersPublishedTileRepresentations()
        {
            var catalog = new BaselineTileAbrCatalog
            {
                Grid = 4,
                RepresentationRatios = new[] { 1f, .5f, .25f, .125f, .0625f },
                Objects = new[]
                {
                    new BaselineTileAbrObject
                    {
                        ObjectId = 0,
                        BoundsMin = new Vector3(-1, -1, -1),
                        BoundsMax = new Vector3(1, 1, 1),
                        Tiles = new[]
                        {
                            new BaselineTileAbrTile
                            {
                                TileId = 42, PointCount = 1000,
                                RepresentationBytes = new uint[] { 1000, 800, 600, 400, 200 }
                            }
                        }
                    }
                }
            };
            var selected = new BaselineTileAbr(catalog).Select(
                new Vector3(0, 0, 4), Vector3.back, .048f, 30);
            Assert.AreEqual(1, selected.Length);
            Assert.AreEqual(4, selected[0].RepresentationId,
                "a 200-byte/frame budget should globally select the lowest PDL");
        }

        [Test]
        public void ViVoClientAbrUsesSixthRepresentationAsBandwidthFallback()
        {
            var catalog = new BaselineTileAbrCatalog
            {
                Grid = 4,
                RepresentationRatios = new[] { 1f, .5f, .25f, .125f, .0625f, .03125f },
                Objects = new[]
                {
                    new BaselineTileAbrObject
                    {
                        ObjectId = 0,
                        BoundsMin = new Vector3(-1, -1, -1),
                        BoundsMax = new Vector3(1, 1, 1),
                        Tiles = new[]
                        {
                            new BaselineTileAbrTile
                            {
                                TileId = 42, PointCount = 1000,
                                RepresentationBytes = new uint[]
                                    { 1200, 900, 650, 450, 300, 150 }
                            }
                        }
                    }
                }
            };
            var selected = new BaselineTileAbr(catalog).Select(
                new Vector3(0, 0, 4), Vector3.back, .036f, 30);
            Assert.AreEqual(1, selected.Length);
            Assert.AreEqual(5, selected[0].RepresentationId);
        }

        [Test]
        public void ViVoClientCanPublishRawViewpointPriorityWithoutWorstCaseBudgetFit()
        {
            var catalog = new BaselineTileAbrCatalog
            {
                Grid = 4,
                RepresentationRatios = new[] { 1f, .5f, .25f, .125f, .0625f, .03125f },
                Objects = new[]
                {
                    new BaselineTileAbrObject
                    {
                        ObjectId = 0,
                        BoundsMin = new Vector3(-1, -1, -1),
                        BoundsMax = new Vector3(1, 1, 1),
                        Tiles = new[]
                        {
                            new BaselineTileAbrTile
                            {
                                TileId = 42, PointCount = 1000,
                                RepresentationBytes = new uint[]
                                    { 1200, 900, 650, 450, 300, 150 }
                            }
                        }
                    }
                }
            };
            var selected = new BaselineTileAbr(catalog).Select(
                new Vector3(0, 0, 4), Vector3.back, .001f, 30,
                fitThroughput: false);
            Assert.AreEqual(1, selected.Length);
            Assert.Less(selected[0].RepresentationId, 5,
                "raw DV/VV/OV priority must not be collapsed by the conservative size envelope");
        }

        sealed class ThreeByteReadStream : MemoryStream
        {
            public ThreeByteReadStream(byte[] bytes) : base(bytes) { }
            public override int Read(byte[] buffer, int offset, int count) =>
                base.Read(buffer, offset, System.Math.Min(3, count));
        }

        [Test]
        public void QuestHudPrefersAUsablePrivateIpv4Address()
        {
            Assert.AreEqual("10.188.62.44", StreamingController.PreferLanIpv4(new[]
            {
                "127.0.0.1", "169.254.2.4", "10.188.62.44", "8.8.8.8"
            }));
            Assert.AreEqual("Unavailable",
                StreamingController.PreferLanIpv4(new[] { "127.0.0.1", "invalid" }));
        }

        [Test]
        public void SplitTextureFramesMapOneToOneAcrossPartBoundary()
        {
            Assert.IsTrue(VolumetricRenderer.TryMapTextureFrame(
                60, 2, 0, 29, out var lastFirstPart));
            Assert.AreEqual(29, lastFirstPart);
            Assert.IsTrue(VolumetricRenderer.TryMapTextureFrame(
                60, 2, 1, 0, out var firstSecondPart));
            Assert.AreEqual(30, firstSecondPart);
            Assert.IsFalse(VolumetricRenderer.TryMapTextureFrame(
                60, 2, 1, 30, out _));
        }

        [Test]
        public void SixtyFrameClipAdvancesOnceAndHoldsFrameFiftyNine()
        {
            var frame = 0;
            for (var tick = 1; tick < 60; tick++)
                frame = VolumetricRenderer.AdvanceClipFrame(frame, 60, 1);
            Assert.AreEqual(59, frame);
            Assert.AreEqual(59, VolumetricRenderer.AdvanceClipFrame(frame, 60, 1));
        }

        [Test]
        public void PlaybackWaitsForReadyContentAndIgnoresPolicyFrozenBuffers()
        {
            var manager = new ObjectBufferManager(startupTarget: 2, startupGrace: 3);
            var manifest = new StreamManifest
            {
                Objects = new Dictionary<string, ManifestObject>
                {
                    ["visible"] = Obj(1, Rep("low-visible", 10, 20)),
                    ["frozen"] = Obj(0.1f, Rep("low-frozen", 10, 20)),
                }
            };
            manager.Initialize(manifest);
            manager.Get("frozen").Freeze();

            manager.Tick(4);
            Assert.IsFalse(manager.PlaybackStarted, "grace alone must not start an empty scene");

            manager.Get("visible").Add(2);
            manager.Tick(0.1f);
            Assert.IsTrue(manager.PlaybackStarted);
            Assert.Greater(manager.MinimumLevel, 0);
        }

        [Test]
        public void StartupBufferDepthAbsorbsALateSegment()
        {
            // Transfers occupy ~89% of the segment interval, so arrivals land
            // just before they are needed and a gap that stretches to the 2.6s
            // worst case measured on the headset (seg 14 -> 15) starves playback
            // by the excess. One segment of startup depth leaves no margin to
            // absorb it; two does, and the paced request loop cannot rebuild a
            // cushion afterwards either way.
            Assert.Greater(StallAfterLateArrival(startupSegments: 1), 0.5f);
            Assert.AreEqual(0f, StallAfterLateArrival(startupSegments: 2), 0.01f);
        }

        static float StallAfterLateArrival(int startupSegments)
        {
            const float segment = 2f;
            const float tick = 0.1f;
            var manager = new ObjectBufferManager(
                startupSegments * segment, startupSegments * segment + segment);
            manager.Initialize(new StreamManifest
            {
                Objects = new Dictionary<string, ManifestObject>
                {
                    ["solo"] = Obj(1, Rep("r", 10, 20)),
                }
            });
            var arrivals = new List<float>();
            var at = 1.8f;
            for (var i = 0; i < 12; i++)
            {
                arrivals.Add(at);
                at += i == 6 ? 2.6f : 2f;
            }
            var next = 0;
            for (var step = 0; step * tick < at; step++)
            {
                while (next < arrivals.Count && arrivals[next] <= step * tick)
                {
                    manager.Get("solo").Add(segment);
                    next++;
                }
                manager.Tick(tick);
            }
            Assert.IsTrue(manager.PlaybackStarted,
                "the startup target must be reachable at the paced arrival rate");
            return manager.Get("solo").TotalStallSeconds;
        }

        [Test]
        public void ResolvesCanonicalTextureUrl()
        {
            var paths = new RepresentationPaths
            {
                TextureUrl = "/files/media/dancer/r_a/dancer.mp4"
            };
            Assert.AreEqual(
                "http://server:3000/files/media/dancer/r_a/dancer.mp4",
                MediaPaths.TextureUrl("http://server:3000", paths));
        }

        [Test]
        public void ResolvesLengthPrefixedGeometryBundleUrl()
        {
            var rep = Rep("r", 10, 20);
            rep.Paths = new RepresentationPaths
            {
                GeometryUrlPattern =
                    "/files/media/dancer/r/dancer_fr%04d_qp11.drc"
            };
            Assert.AreEqual(
                "http://server:3000/api/geometry-bundle?pattern=%2Ffiles%2Fmedia%2Fdancer%2Fr%2Fdancer_fr%2504d_qp11.drc&start=1&count=60",
                MediaPaths.GeometryBundleUrl("http://server:3000", rep, 1, 60));
        }

        [Test]
        public void ExtractsLengthPrefixedGeometryBundle()
        {
            var root = Path.Combine(Path.GetTempPath(), "vs4d-bundle-" +
                System.Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(root);
            try
            {
                var bundle = Path.Combine(root, "geometry.v4db");
                using (var stream = File.Create(bundle))
                using (var writer = new BinaryWriter(stream))
                {
                    writer.Write(new byte[] { (byte)'V', (byte)'4', (byte)'D', (byte)'B' });
                    writer.Write(1);
                    writer.Write(2);
                    writer.Write((uint)3);
                    writer.Write((uint)2);
                    writer.Write(new byte[] { 1, 2, 3, 4, 5 });
                }
                var frames = new[]
                {
                    Path.Combine(root, "frame0.drc"),
                    Path.Combine(root, "frame1.drc")
                };
                GeometryBundle.Extract(bundle, frames);
                CollectionAssert.AreEqual(new byte[] { 1, 2, 3 }, File.ReadAllBytes(frames[0]));
                CollectionAssert.AreEqual(new byte[] { 4, 5 }, File.ReadAllBytes(frames[1]));

                // The decode path reads one frame at a time straight from the
                // bundle: no .drc files on Quest storage, and no segment-sized
                // managed buffer for the garbage collector to reclaim.
                var index = GeometryBundle.ReadIndex(bundle, 2);
                Assert.AreEqual(2, index.FrameCount);
                CollectionAssert.AreEqual(new byte[] { 1, 2, 3 }, index.ReadFrame(0));
                CollectionAssert.AreEqual(new byte[] { 4, 5 }, index.ReadFrame(1));
                Assert.Throws<InvalidDataException>(() => GeometryBundle.ReadIndex(bundle, 3));
            }
            finally { Directory.Delete(root, true); }
        }

        [Test]
        public void RejectsNonMp4CanonicalTexture()
        {
            var paths = new RepresentationPaths
            {
                TextureUrl = "/files/media/dancer/r_a/dancer.hevc"
            };
            Assert.Throws<System.InvalidOperationException>(
                () => MediaPaths.TextureUrl("http://server:3000", paths));
        }

        [Test]
        public void ResolvesSplitTextureUrlsAndSegmentSpecificCacheKeys()
        {
            var paths = new RepresentationPaths
            {
                TextureUrls = new List<string>
                {
                    "/files/media/dancer/part00.mp4",
                    "/files/media/dancer/part01.mp4",
                }
            };
            CollectionAssert.AreEqual(new[]
            {
                "http://server:3000/files/media/dancer/part00.mp4",
                "http://server:3000/files/media/dancer/part01.mp4",
            }, MediaPaths.TextureUrls("http://server:3000", paths));
            Assert.AreNotEqual(
                MediaPaths.RepresentationCacheKey("r_a", 1),
                MediaPaths.RepresentationCacheKey("r_a", 61));
        }

        [Test]
        public void WarmedGeometryKeyMatchesTheKeyPlaybackLooksUp()
        {
            // The warm-up publishes one directory per (object, QP); playback
            // requests a resolution/CRF representation that happens to share
            // that QP. If these two derivations ever diverge the cache is
            // silently populated with keys nothing reads.
            var warmed = GeometryWarmup.CacheKeyFor(new GeometryWarmupEntry
            {
                ObjectName = "dancer",
                Qp = 11,
                StartNumber = 61,
                FrameCount = 60,
                GeometryUrlPattern = "/files/media/dancer/warmup_qp11/dancer_fr%04d_qp11.drc",
            });
            var played = MediaPaths.GeometryCacheKey(new Representation
            {
                Id = "r_res960_crf26_qp11",
                Paths = new RepresentationPaths
                {
                    GeometryUrlPattern =
                        "/files/media/dancer/r_res960_crf26_qp11/dancer_fr%04d_qp11.drc",
                },
            }, 61);
            Assert.AreEqual(played, warmed);
            Assert.AreEqual("dancer_fr%04d_qp11.drc-fr000061", warmed);
        }

        [Test]
        public void GeometryCacheKeyIgnoresTextureRepresentationKnobs()
        {
            var lowTexture = Rep("r_res240_crf35_qp11", 10, 20);
            lowTexture.Paths = new RepresentationPaths
            {
                GeometryUrlPattern = "/files/media/dancer/low/dancer_fr%04d_qp11.drc"
            };
            var highTexture = Rep("r_res1920_crf20_qp11", 30, 40);
            highTexture.Paths = new RepresentationPaths
            {
                GeometryUrlPattern = "/files/media/dancer/high/dancer_fr%04d_qp11.drc"
            };
            var differentGeometry = Rep("r_res1920_crf20_qp15", 30, 40);
            differentGeometry.Paths = new RepresentationPaths
            {
                GeometryUrlPattern = "/files/media/dancer/high/dancer_fr%04d_qp15.drc"
            };

            Assert.AreEqual(
                MediaPaths.GeometryCacheKey(lowTexture, 1),
                MediaPaths.GeometryCacheKey(highTexture, 1));
            Assert.AreNotEqual(
                MediaPaths.GeometryCacheKey(lowTexture, 1),
                MediaPaths.GeometryCacheKey(differentGeometry, 1));
        }

        [Test]
        public async Task DecodedGeometryCacheRoundTripsQuestPackedFrames()
        {
            Assert.AreEqual(12, Marshal.SizeOf<PackedGeometryVertex>());
            var decoded = new DecodedMeshData
            {
                Vertices = new[]
                {
                    new Vector3(-1.5f, 0.2f, 3.1f),
                    new Vector3(2.5f, 1.8f, -0.4f),
                    new Vector3(0.1f, 4.2f, 1.7f),
                },
                Uvs = new[]
                {
                    new Vector2(-0.25f, 0.1f),
                    new Vector2(1.25f, 0.5f),
                    new Vector2(0.4f, 1.1f),
                },
                Indices = new[] { 0, 1, 2 },
            };
            var packed = PackedGeometryFrame.FromDecoded(decoded);
            Assert.IsNull(packed.Indices32);
            CollectionAssert.AreEqual(new ushort[] { 0, 1, 2 }, packed.Indices16);

            var temporary = Path.Combine(Path.GetTempPath(),
                "vs4d-geometry-cache-test-" + System.Guid.NewGuid().ToString("N"));
            try
            {
                var cache = new DecodedGeometryCache(1, 1, temporary);
                await cache.StoreAsync("dancer", "qp11-fr000001", new[] { packed });
                Assert.IsTrue(cache.Contains("dancer", "qp11-fr000001"));
                var loaded = await cache.LoadAsync("dancer", "qp11-fr000001");
                Assert.NotNull(loaded);
                Assert.AreEqual(1, loaded.Count);
                Assert.AreEqual(3, loaded[0].Vertices.Length);
                CollectionAssert.AreEqual(packed.Indices16, loaded[0].Indices16);
                Assert.AreEqual(packed.Bounds, loaded[0].Bounds);
                Assert.AreEqual(packed.UvMin, loaded[0].UvMin);
                Assert.AreEqual(packed.UvSize, loaded[0].UvSize);
            }
            finally
            {
                if (Directory.Exists(temporary)) Directory.Delete(temporary, true);
            }
        }

        [Test]
        public void ReservationAccountsForPartialDownloadsAndRetries()
        {
            var r = new TransferReservation(10000000);
            var file = new object();
            long progress = 2000000;
            r.Progress(file, () => progress);
            Assert.AreEqual(8000000, r.Remaining);
            progress = 6000000;
            Assert.AreEqual(84, TransferReservation.AvailableMbps(100, r.Remaining, 2));
            r.Progress(file, null); // A failed attempt will restart at byte zero.
            Assert.AreEqual(10000000, r.Remaining);
            r.Completed(8000000);
            Assert.AreEqual(92, TransferReservation.AvailableMbps(100, r.Remaining, 2));
            Assert.AreEqual(0, TransferReservation.AvailableMbps(5, r.Remaining, 2));
            r.Completed(2000001);
            Assert.AreEqual(0, r.Remaining);
        }

        [Test]
        public void EncodedFloorsRemainAffordableAndUpgradesCannotAccumulateRoundingCredit()
        {
            var objects = Enumerable.Range(0, 3).ToDictionary(i => i.ToString(),
                i => Obj(1f/3f, Rep("floor", 1.01f, 1), Rep("upgrade", 1.09f, 2)));
            var menu = new StreamManifest { BitrateSource = "encoded", Objects = objects };
            var pick = new MckpAbr().Select(menu, 3.14f);
            Assert.AreEqual(3, pick.Combo.Count);
            Assert.AreEqual(1, pick.Combo.Values.Count(r => r.Id == "upgrade"));
            Assert.LessOrEqual(pick.TotalBitrate, 3.14f);
        }

        [Test]
        public void DeficitFreezesLowestWeightObject()
        {
            var manifest = new StreamManifest
            {
                Objects = new Dictionary<string, ManifestObject>
                {
                    ["important"] = Obj(0.9f, Rep("low-a", 10, 20), Rep("high-a", 20, 30)),
                    ["background"] = Obj(0.1f, Rep("low-b", 10, 20), Rep("high-b", 20, 30)),
                }
            };
            var result = new MckpAbr().Select(manifest, 10);
            Assert.IsTrue(result.Deficit);
            Assert.AreEqual(new[] { "background" }, result.FrozenObjects);
            Assert.AreEqual("low-a", result.Combo["important"].Id);
        }

        [Test]
        public void GeometryTextureAblationLocksEachObjectToItsMiddleRepresentation()
        {
            var manifest = new StreamManifest
            {
                Objects = new Dictionary<string, ManifestObject>
                {
                    ["performer"] = Obj(1f,
                        Rep("low", 5, 10), Rep("middle", 10, 20),
                        Rep("high", 20, 40)),
                }
            };
            var abr = new MckpAbr(new ObjectBufferManager(),
                geometryTextureAdaptationEnabled: false,
                globalAllocationEnabled: true);

            var first = abr.Select(manifest, 100);
            Assert.AreEqual("middle", first.Combo["performer"].Id);

            manifest.Objects["performer"].Representations = new List<Representation>
            {
                Rep("low", 4, 9), Rep("middle", 12, 22), Rep("high", 25, 45),
            };
            var later = abr.Select(manifest, 100);
            Assert.AreEqual("middle", later.Combo["performer"].Id,
                "the fixed operating point must survive later ladder changes");
        }

        [Test]
        public void MeshReduceAdmitsEveryObjectEvenWhenThePredictionOvershoots()
        {
            var manifest = new StreamManifest { Type = "meshreduce" };
            manifest.Objects["a"] = Obj(0.5f, Rep("scene-setting", 6, 0));
            manifest.Objects["b"] = Obj(0.5f, Rep("scene-setting", 4, 0));
            var abr = new MckpAbr();
            var selection = abr.SelectMeshReduce(manifest, 5);
            Assert.AreEqual(2, selection.Combo.Count);
            Assert.AreEqual(10f, selection.TotalBitrate);
            Assert.IsTrue(selection.Deficit);
            Assert.IsEmpty(selection.Skipped);
        }

        [Test]
        public void NoGlobalAllocationSplitsOnlySurplusEquallyAfterObjectFloors()
        {
            var manifest = new StreamManifest
            {
                Objects = new Dictionary<string, ManifestObject>
                {
                    ["large-floor"] = Obj(0.5f,
                        Rep("large-low", 4, 10), Rep("large-high", 8, 40)),
                    ["small-floor"] = Obj(0.5f,
                        Rep("small-low", 2, 10), Rep("small-high", 10, 50)),
                }
            };
            var abr = new MckpAbr(new ObjectBufferManager(),
                geometryTextureAdaptationEnabled: true,
                globalAllocationEnabled: false);

            var selected = abr.Select(manifest, 12);
            Assert.AreEqual("large-low", selected.Combo["large-floor"].Id);
            Assert.AreEqual("small-low", selected.Combo["small-floor"].Id);
            Assert.LessOrEqual(selected.TotalBitrate, 12);
        }

        [Test]
        public void FutureBandwidthDeficitDoesNotMutateCurrentPlaybackPolicy()
        {
            var manifest = new StreamManifest
            {
                Objects = new Dictionary<string, ManifestObject>
                {
                    ["important"] = Obj(0.9f, Rep("low-a", 10, 20)),
                    ["background"] = Obj(0.1f, Rep("low-b", 10, 20)),
                }
            };
            var manager = new ObjectBufferManager();
            manager.Get("important").Add(2);
            manager.Get("background").Add(2);

            var future = new MckpAbr(manager).Select(manifest, 10);

            CollectionAssert.Contains(future.FrozenObjects, "background");
            Assert.IsFalse(manager.Get("background").FrozenByPolicy,
                "a future ABR decision must not freeze the segment playing now");
        }

        [Test]
        public void BandwidthDeficitPolicyChangesOnlyAtPresentationBoundary()
        {
            var manager = new ObjectBufferManager();
            var important = manager.Get("important");
            var background = manager.Get("background");
            important.Add(2);
            background.Add(2);

            manager.ApplyBandwidthDeficitPolicy(new[] { "background" });
            Assert.IsFalse(important.FrozenByPolicy);
            Assert.IsTrue(background.FrozenByPolicy);
            Assert.AreEqual(ObjectBuffer.BandwidthDeficitPolicyReason,
                background.PolicyFreezeReason);

            var held = background.Level;
            background.Consume(0.5f);
            Assert.AreEqual(held, background.Level, 0.0001f);

            manager.ApplyBandwidthDeficitPolicy(System.Array.Empty<string>());
            Assert.IsFalse(background.FrozenByPolicy);
            background.Consume(0.5f);
            Assert.Less(background.Level, held,
                "the next segment's non-frozen policy must resume consumption");
        }

        [Test]
        public void SufficientBudgetSelectsEveryObjectWithoutDecoderCap()
        {
            var objects = Enumerable.Range(0, 9).ToDictionary(
                i => $"object-{i}",
                i => Obj(1f / 9f, Rep($"rep-{i}", 10, 20)));
            var result = new MckpAbr().Select(new StreamManifest { Objects = objects }, 100);
            Assert.AreEqual(9, result.Combo.Count);
            Assert.AreEqual(0, result.Skipped.Count);
        }

        [Test]
        public void ViewCullingWaitsForPlayableContentThenFreezesLastClip()
        {
            var manifest = new StreamManifest
            {
                Objects = new Dictionary<string, ManifestObject>
                {
                    ["visible"] = Obj(0.8f, Rep("visible-low", 10, 20)),
                    ["outside"] = Obj(0.2f, Rep("outside-low", 10, 20)),
                }
            };
            var manager = new ObjectBufferManager(startupTarget: 1, startupGrace: 2);
            var abr = new MckpAbr(manager);
            var views = new Dictionary<string, ViewPriority>
            {
                ["visible"] = new ViewPriority(),
                ["outside"] = new ViewPriority
                {
                    InFov = false,
                    Culled = true,
                    CullReason = "predicted-outside-view",
                },
            };

            var startup = abr.Select(manifest, 100, views);
            Assert.AreEqual(2, startup.Combo.Count,
                "objects need a playable clip before policy culling can hold one");
            manager.Get("visible").Add(1);
            manager.Get("outside").Add(1);
            manager.Tick(0.01f);
            Assert.IsTrue(manager.PlaybackStarted);

            var culled = abr.Select(manifest, 100, views);
            Assert.AreEqual(2, culled.Combo.Count);
            Assert.AreEqual(new[] { "outside" }, culled.FrozenObjects);
            Assert.AreEqual(new[] { "outside" }, culled.WarmObjects);
            Assert.AreEqual("outside-low", culled.Combo["outside"].Id);
            Assert.IsTrue(manager.Get("outside").FrozenByPolicy);
            Assert.AreEqual("predicted-outside-view",
                manager.Get("outside").PolicyFreezeReason);

            var heldLevel = manager.Get("outside").Level;
            manager.Tick(0.5f);
            Assert.AreEqual(heldLevel, manager.Get("outside").Level, 0.0001f,
                "a frozen visual must preserve unplayed buffer for fast resume");
            manager.Get("outside").Add(1);
            Assert.IsTrue(manager.Get("outside").FrozenByPolicy,
                "an older in-flight download must not clear a newer view freeze");

            views["outside"] = new ViewPriority { InFov = true, Culled = false };
            var returned = abr.Select(manifest, 100, views);
            Assert.IsTrue(returned.Combo.ContainsKey("outside"));
            Assert.IsTrue(manager.Get("outside").FrozenByPolicy,
                "re-entry must retain the last frame until current content is ready");
            Assert.IsTrue(returned.RecoveryTokens.TryGetValue("outside", out var token));
            Assert.IsTrue(manager.Get("outside").CompleteViewRecovery(token, 0.75f));
            Assert.IsFalse(manager.Get("outside").FrozenByPolicy);
            Assert.AreEqual(0.75f, manager.Get("outside").Level, 0.0001f);
        }

        [Test]
        public void ViewCullingReallocatesItsBitrateToVisibleObjects()
        {
            var manifest = new StreamManifest
            {
                Objects = new Dictionary<string, ManifestObject>
                {
                    ["visible"] = Obj(0.8f,
                        Rep("visible-low", 10, 10), Rep("visible-high", 20, 50)),
                    ["outside"] = Obj(0.2f,
                        Rep("outside-low", 10, 10), Rep("outside-high", 20, 50)),
                }
            };
            var manager = new ObjectBufferManager(startupTarget: 1, startupGrace: 2);
            var abr = new MckpAbr(manager);
            var views = new Dictionary<string, ViewPriority>
            {
                ["visible"] = new ViewPriority { InFov = true },
                ["outside"] = new ViewPriority
                {
                    Culled = true, CullReason = "predicted-outside-view",
                },
            };
            abr.Select(manifest, 30, views);
            manager.Get("visible").Add(1);
            manager.Get("outside").Add(1);
            manager.Tick(0.01f);

            var selected = abr.Select(manifest, 30, views);
            Assert.AreEqual(2, selected.Combo.Count);
            Assert.AreEqual("visible-high", selected.Combo["visible"].Id,
                "culled quality surplus should be available to the visible object");
            Assert.AreEqual("outside-low", selected.Combo["outside"].Id,
                "a warm object must stay at its cheapest recovery rung");
            Assert.AreEqual(new[] { "outside" }, selected.WarmObjects);
            Assert.AreEqual(30, selected.TotalBitrate, 0.0001f);
        }

        [Test]
        public void NewCullInvalidatesAnInflightViewRecovery()
        {
            var buffer = new ObjectBuffer("dancer");
            buffer.Add(2);
            buffer.Freeze("predicted-outside-view");
            var token = buffer.BeginViewRecovery();
            Assert.IsTrue(buffer.IsRecoveryCurrent(token));

            buffer.Freeze("predicted-outside-view");
            Assert.IsFalse(buffer.IsRecoveryCurrent(token));
            Assert.IsFalse(buffer.CompleteViewRecovery(token, 1));
            Assert.IsTrue(buffer.FrozenByPolicy);
        }

        [Test]
        public void OrbitViewCullingUsesWholeBoundsAndDistanceThreshold()
        {
            var pose = new Pose6Dof();
            var visible = OrbitViewCulling.Classify(
                pose, new Vector3(0, 0, 5), 0.5f, 90, 1, 12, 0);
            Assert.IsTrue(visible.InFov);
            Assert.IsFalse(visible.Culled);
            Assert.AreEqual(4.5f, visible.Distance, 0.0001f);

            // Although its centre is outside the nominal side plane, the
            // object's two-metre bounding sphere still intersects the view.
            var edge = OrbitViewCulling.Classify(
                pose, new Vector3(6, 0, 5), 2f, 90, 1, 12, 0);
            Assert.IsFalse(edge.Culled);

            var behind = OrbitViewCulling.Classify(
                pose, new Vector3(0, 0, -5), 0.5f, 90, 1, 12, 0);
            Assert.IsTrue(behind.Culled);
            Assert.AreEqual("predicted-outside-view", behind.CullReason);

            var distant = OrbitViewCulling.Classify(
                pose, new Vector3(0, 0, 20), 0.5f, 90, 1, 12, 0);
            Assert.IsTrue(distant.InFov);
            Assert.IsTrue(distant.Culled);
            Assert.AreEqual("predicted-too-far", distant.CullReason);

            var predictionOvershoot = OrbitViewCulling.Conservative(
                visible, behind);
            Assert.IsFalse(predictionOvershoot.Culled,
                "prediction alone must not cull a currently visible object");
            Assert.IsTrue(predictionOvershoot.LiveInFov);
            Assert.IsFalse(predictionOvershoot.InFov);
            var agreedOutside = OrbitViewCulling.Conservative(behind, behind);
            Assert.IsTrue(agreedOutside.Culled);
        }

        [Test]
        public void GeometryPreparationPriorityFavorsViewedStarvedObject()
        {
            var basketball = StreamingController.GeometryPreparationPriority(
                25, 0.732112f, 0, true);
            var mitch = StreamingController.GeometryPreparationPriority(
                25, 0.026340263f, 1.6f, true);

            Assert.Greater(basketball, mitch);
            Assert.Greater(basketball - mitch, 700_000);
        }

        [Test]
        public void BufferDistinguishesStartupMissingPolicyFreezeAndStarvedFreeze()
        {
            var buffer = new ObjectBuffer("dancer");
            Assert.AreEqual(ObjectPlaybackState.Missing, buffer.State);
            buffer.Freeze();
            buffer.Consume(0.5f);
            Assert.AreEqual(ObjectPlaybackState.Frozen, buffer.State);
            Assert.AreEqual(0, buffer.TotalStallSeconds);
            Assert.AreEqual(0.5f, buffer.TotalFrozenSeconds, 0.0001f);
            buffer.Unfreeze();
            buffer.Consume(0.5f);
            Assert.AreEqual(ObjectPlaybackState.Missing, buffer.State);
            Assert.AreEqual(0.5f, buffer.TotalStallSeconds, 0.0001f);

            buffer.Add(0.25f);
            buffer.Consume(0.5f);
            Assert.AreEqual(ObjectPlaybackState.Frozen, buffer.State,
                "a previously playable object must hold its last complete clip");
            Assert.AreEqual(0.75f, buffer.TotalStallSeconds, 0.0001f,
                "starved freezes remain stalls for QoE accounting");
            Assert.IsFalse(buffer.FrozenByPolicy);
        }

        [Test]
        public void InitialHeadPoseRoundTripsToOpen3dCamera()
        {
            var cameraObject = new GameObject("camera-test");
            var rootObject = new GameObject("root-test");
            try
            {
                var camera = cameraObject.AddComponent<Camera>();
                cameraObject.transform.SetPositionAndRotation(
                    new Vector3(1.2f, 1.6f, -0.7f), Quaternion.Euler(3, 37, -2));
                var converter = new Open3dCameraConverter(0.001f);
                converter.Initialize(camera, rootObject.transform);
                var actual = (JArray)converter.CurrentJson()["extrinsic"];
                var expected = (JArray)JObject.Parse(
                    Resources.Load<TextAsset>("view_00").text)["extrinsic"];
                Assert.AreEqual(expected.Count, actual.Count);
                for (var i = 0; i < expected.Count; i++)
                    Assert.AreEqual(expected[i].Value<float>(), actual[i].Value<float>(),
                        0.002f, $"matrix index {i}");
            }
            finally
            {
                Object.DestroyImmediate(cameraObject);
                Object.DestroyImmediate(rootObject);
            }
        }

        [Test]
        public void StreamedWorldStaysFixedWhenHeadPoseChanges()
        {
            var cameraObject = new GameObject("moving-camera-test");
            var rootObject = new GameObject("fixed-root-test");
            try
            {
                var camera = cameraObject.AddComponent<Camera>();
                cameraObject.transform.SetPositionAndRotation(
                    new Vector3(0.2f, 1.7f, -0.4f), Quaternion.Euler(0, 20, 0));
                var converter = new Open3dCameraConverter(0.001f);
                converter.Initialize(camera, rootObject.transform);
                var anchoredPosition = rootObject.transform.position;
                var anchoredRotation = rootObject.transform.rotation;

                cameraObject.transform.SetPositionAndRotation(
                    new Vector3(2.3f, 1.4f, 1.1f), Quaternion.Euler(12, 145, -4));
                _ = converter.CurrentJson();

                Assert.AreEqual(anchoredPosition, rootObject.transform.position);
                Assert.Less(Quaternion.Angle(anchoredRotation, rootObject.transform.rotation), 0.001f);
            }
            finally
            {
                Object.DestroyImmediate(cameraObject);
                Object.DestroyImmediate(rootObject);
            }
        }

        [Test]
        public void PredictedPoseConversionDoesNotMoveOrReplaceTheLiveCamera()
        {
            var cameraObject = new GameObject("predicted-camera-test");
            var rootObject = new GameObject("predicted-root-test");
            try
            {
                var camera = cameraObject.AddComponent<Camera>();
                cameraObject.transform.SetPositionAndRotation(
                    new Vector3(0.2f, 1.7f, -0.4f), Quaternion.Euler(0, 20, 0));
                var converter = new Open3dCameraConverter(0.001f);
                converter.Initialize(camera, rootObject.transform);
                var livePosition = cameraObject.transform.position;
                var liveRotation = cameraObject.transform.rotation;
                var liveExtrinsic = (JArray)converter.CurrentJson()["extrinsic"];

                var samePoseExtrinsic = (JArray)converter.JsonForPose(
                    livePosition, liveRotation)["extrinsic"];
                Assert.AreEqual(liveExtrinsic.Count, samePoseExtrinsic.Count);
                for (var i = 0; i < liveExtrinsic.Count; i++)
                    Assert.AreEqual(liveExtrinsic[i].Value<float>(),
                        samePoseExtrinsic[i].Value<float>(), 0.0001f, $"matrix index {i}");

                _ = converter.JsonForPose(
                    livePosition + Vector3.one, Quaternion.Euler(12, 145, -4));
                Assert.AreEqual(livePosition, cameraObject.transform.position);
                Assert.Less(Quaternion.Angle(liveRotation, cameraObject.transform.rotation), 0.001f);
            }
            finally
            {
                Object.DestroyImmediate(cameraObject);
                Object.DestroyImmediate(rootObject);
            }
        }

        [Test]
        public void SceneRelativeTrajectoryRoundTripsAcrossDifferentQuestAnchors()
        {
            var sourceCameraObject = new GameObject("source-camera-test");
            var sourceRootObject = new GameObject("source-root-test");
            var replayCameraObject = new GameObject("replay-camera-test");
            var replayRootObject = new GameObject("replay-root-test");
            try
            {
                var sourceCamera = sourceCameraObject.AddComponent<Camera>();
                sourceCameraObject.transform.SetPositionAndRotation(
                    new Vector3(0.2f, 1.7f, -0.4f), Quaternion.Euler(0, 20, 0));
                var source = new Open3dCameraConverter(0.001f);
                source.Initialize(sourceCamera, sourceRootObject.transform);
                var archived = (JArray)source.JsonForPose(
                    new Vector3(1.3f, 1.5f, 0.8f),
                    Quaternion.Euler(9, 132, -3))["extrinsic"];
                var values = archived.Select(value => value.Value<double>()).ToArray();

                // A later Quest session can begin in an unrelated tracking-space
                // location and orientation. The reconstructed Unity pose differs,
                // but its content-space Open3D camera must be identical.
                var replayCamera = replayCameraObject.AddComponent<Camera>();
                replayCameraObject.transform.SetPositionAndRotation(
                    new Vector3(-4.1f, 0.9f, 2.7f), Quaternion.Euler(-7, 281, 4));
                var replay = new Open3dCameraConverter(0.001f);
                replay.Initialize(replayCamera, replayRootObject.transform);
                var pose = replay.WorldPoseForOpen3dExtrinsic(values);
                var roundTrip = (JArray)replay.JsonForPose(
                    pose.Position, pose.Rotation)["extrinsic"];

                Assert.AreEqual(archived.Count, roundTrip.Count);
                for (var i = 0; i < archived.Count; i++)
                    Assert.AreEqual(archived[i].Value<float>(),
                        roundTrip[i].Value<float>(), 0.003f, $"matrix index {i}");

                var trajectory = new OfflineViewpointTrajectory(
                    new OfflineTrajectoryPayload
                    {
                        schemaVersion = 2,
                        coordinateSpace = "open3d-camera-extrinsic-column-major",
                        sourceBroadcastId = "p00-source",
                        samples = new[]
                        {
                            new[] { 0.0 }.Concat(values).ToArray(),
                            new[] { 20.0 }.Concat(values).ToArray(),
                        },
                    }, replay);
                Assert.AreEqual(2, trajectory.Count);
                Assert.AreEqual("p00-source", trajectory.SourceBroadcastId);
                Assert.Less(Vector3.Distance(pose.Position,
                    trajectory.Sample(10).Position), 0.001f);
            }
            finally
            {
                Object.DestroyImmediate(sourceCameraObject);
                Object.DestroyImmediate(sourceRootObject);
                Object.DestroyImmediate(replayCameraObject);
                Object.DestroyImmediate(replayRootObject);
            }
        }

        [Test]
        public void QuestWorldLevelModeKeepsDatasetUpAlignedWithGravity()
        {
            var cameraObject = new GameObject("pitched-camera-test");
            var rootObject = new GameObject("level-root-test");
            var floorObject = new GameObject("floor-origin-test");
            try
            {
                var camera = cameraObject.AddComponent<Camera>();
                floorObject.transform.position = new Vector3(0, 0.35f, 0);
                cameraObject.transform.SetPositionAndRotation(
                    new Vector3(0.4f, 1.7f, -0.2f), Quaternion.Euler(22, 41, -13));
                var converter = new Open3dCameraConverter(0.001f);
                converter.Initialize(camera, rootObject.transform, keepWorldLevel: true,
                    floorOrigin: floorObject.transform);

                Assert.Greater(Vector3.Dot(rootObject.transform.up, Vector3.up), 0.99999f);
                Assert.Less(Mathf.Abs(rootObject.transform.forward.y), 0.00001f);
                Assert.Less(Mathf.Abs(rootObject.transform.right.y), 0.00001f);
                Assert.AreEqual(floorObject.transform.position.y, rootObject.transform.position.y, 0.00001f);
            }
            finally
            {
                Object.DestroyImmediate(cameraObject);
                Object.DestroyImmediate(rootObject);
                Object.DestroyImmediate(floorObject);
            }
        }

        [Test]
        public void LocomotionStaysInsideStageFrontViewingArea()
        {
            var inside = QuestLocomotion.ClampStageFrontLocalPoint(
                new Vector3(1.5f, 1.7f, -6.5f), 12f, 5f, 25f);
            Assert.AreEqual(new Vector3(1.5f, 1.7f, -6.5f), inside);

            var pastStageAndSide = QuestLocomotion.ClampStageFrontLocalPoint(
                new Vector3(15f, 1.7f, -3f), 12f, 5f, 25f);
            Assert.AreEqual(new Vector3(12f, 1.7f, -5f), pastStageAndSide);

            var tooFarBackAndSide = QuestLocomotion.ClampStageFrontLocalPoint(
                new Vector3(-15f, 1.7f, -30f), 12f, 5f, 25f);
            Assert.AreEqual(new Vector3(-12f, 1.7f, -25f), tooFarBackAndSide);
        }

        [Test]
        public void PinnedDisplayModesIgnoreWhetherAnXrDeviceIsActive()
        {
            Assert.IsFalse(QuestClientConfig.ResolveFlatscreen("xr", false, true));
            Assert.IsFalse(QuestClientConfig.ResolveFlatscreen("xr", false, false));
            Assert.IsTrue(QuestClientConfig.ResolveFlatscreen("flatscreen", true, false));
            Assert.IsTrue(QuestClientConfig.ResolveFlatscreen("FlatScreen ", true, true));
            Assert.AreEqual("auto", QuestClientConfig.NormalizeDisplayMode(null));
            Assert.Throws<System.ArgumentException>(
                () => QuestClientConfig.NormalizeDisplayMode("headset"));
        }

        [Test]
        public void AutoDisplayModeWaitsOutTheGraceBeforeChoosingFlatscreen()
        {
            // A Quest whose OpenXR device has not come up yet must not be
            // dropped into the touch client, so auto stays on XR until the
            // grace period has passed with no device.
            Assert.IsFalse(QuestClientConfig.ResolveFlatscreen("auto", false, false));
            Assert.IsFalse(QuestClientConfig.ResolveFlatscreen("auto", true, false));
            Assert.IsFalse(QuestClientConfig.ResolveFlatscreen("auto", true, true));
            Assert.IsTrue(QuestClientConfig.ResolveFlatscreen("auto", false, true));
        }

        [Test]
        public void FlatscreenDragLooksInTheDirectionOfTheFinger()
        {
            // Half a screen height of drag is half the full sweep, and dragging
            // up looks up, which is negative in Unity's euler pitch.
            var look = FlatscreenInput.LookDegrees(new Vector2(0, 540), 1080);
            Assert.AreEqual(0f, look.x, 0.001f);
            Assert.AreEqual(-FlatscreenInput.LookDegreesPerScreenHeight / 2f, look.y, 0.001f);

            var yaw = FlatscreenInput.LookDegrees(new Vector2(1080, 0), 1080);
            Assert.AreEqual(FlatscreenInput.LookDegreesPerScreenHeight, yaw.x, 0.001f);
            Assert.AreEqual(0f, yaw.y, 0.001f);
        }

        [Test]
        public void FlatscreenPitchStopsShortOfVertical()
        {
            var pitch = 0f;
            for (var step = 0; step < 40; step++) pitch = FlatscreenInput.ClampPitch(pitch, 10f);
            Assert.AreEqual(FlatscreenInput.PitchLimitDegrees, pitch, 0.001f);
            for (var step = 0; step < 80; step++) pitch = FlatscreenInput.ClampPitch(pitch, -10f);
            Assert.AreEqual(-FlatscreenInput.PitchLimitDegrees, pitch, 0.001f);
        }

        [Test]
        public void FlatscreenWalkReachesFullSpeedAtTheConfiguredOffset()
        {
            var span = 1080 * FlatscreenInput.FullSpeedScreenHeightFraction;
            var forward = FlatscreenInput.MoveAxes(new Vector2(0, span), 1080);
            Assert.AreEqual(0f, forward.x, 0.001f);
            Assert.AreEqual(1f, forward.y, 0.001f);

            var half = FlatscreenInput.MoveAxes(new Vector2(0, span / 2f), 1080);
            Assert.AreEqual(0.5f, half.y, 0.001f);

            // A long diagonal drag must not walk faster than a straight one.
            var diagonal = FlatscreenInput.MoveAxes(new Vector2(span * 4, span * 4), 1080);
            Assert.AreEqual(1f, diagonal.magnitude, 0.001f);
        }

        [Test]
        public void VenueCollisionSelectsDeckRiserAndStairsOnly()
        {
            Assert.IsTrue(StartupEnvironment.IsWalkableVenuePart("Stage_M_StageMain_0 0"));
            Assert.IsTrue(StartupEnvironment.IsWalkableVenuePart("Stage.001_M_StageMain_0 0"));
            Assert.IsTrue(StartupEnvironment.IsWalkableVenuePart("Stairs.002_M_StageSecondary_0 0"));
            Assert.IsFalse(StartupEnvironment.IsWalkableVenuePart("Cube.004_M_Girder_0 0"));
            Assert.IsFalse(StartupEnvironment.IsWalkableVenuePart("Main Lamp.006 0"));
        }

        [Test]
        public void WorldLevelFallbackPlacesGroundAtStandingEyeHeight()
        {
            var cameraObject = new GameObject("standing-camera-test");
            var rootObject = new GameObject("standing-root-test");
            try
            {
                var camera = cameraObject.AddComponent<Camera>();
                cameraObject.transform.position = new Vector3(0, 2.25f, 0);
                new Open3dCameraConverter(0.001f).Initialize(
                    camera, rootObject.transform, keepWorldLevel: true);
                Assert.AreEqual(0.55f, rootObject.transform.position.y, 0.00001f);
            }
            finally
            {
                Object.DestroyImmediate(cameraObject);
                Object.DestroyImmediate(rootObject);
            }
        }

        [Test]
        public void PerformerBoundsHaveCollisionPaddingAndMinimumThickness()
        {
            var padded = StartupEnvironment.PaddedObjectBounds(new Vector3(0.7f, 1.8f, 0.02f));
            Assert.AreEqual(0.82f, padded.x, 0.00001f);
            Assert.AreEqual(1.84f, padded.y, 0.00001f);
            Assert.AreEqual(0.2f, padded.z, 0.00001f);
        }

        [Test]
        public void PreviewSceneBoundsCoverEveryMeshPart()
        {
            var scene = new StartupSceneData();
            scene.Meshes.Add(new StartupMeshData
            {
                Vertices = new[] { new Vector3(-2, 0, 1), new Vector3(1, 3, 4) },
            });
            scene.Meshes.Add(new StartupMeshData
            {
                Vertices = new[] { new Vector3(5, -1, -3) },
            });
            Assert.IsTrue(StartupEnvironment.TryCalculateBounds(scene, out var bounds));
            Assert.AreEqual(new Vector3(1.5f, 1, 0.5f), bounds.center);
            Assert.AreEqual(new Vector3(7, 4, 7), bounds.size);
        }

        [Test]
        public void PredictorExtrapolatesConstantVelocityMotion()
        {
            var predictor = new ViewportPredictor(0.5f);
            // 0.5 m/s along x and 40 deg/s of yaw, sampled at 36 Hz.
            for (var i = 0; i <= 18; i++)
            {
                var t = i / 36.0;
                predictor.Add(t, new Pose6Dof
                {
                    X = (float)(0.5 * t),
                    Yaw = Pose6Dof.NormalizeAngle((float)(40.0 * t)),
                });
            }

            Assert.IsTrue(predictor.TryPredict(1.0, out var predicted));
            Assert.AreEqual(0.75f, predicted.X, 0.001f);
            Assert.AreEqual(60f, predicted.Yaw, 0.05f);
        }

        [Test]
        public void PredictorFitsYawStraightThroughTheAngleWrap()
        {
            var predictor = new ViewportPredictor(0.5f);
            for (var i = 0; i <= 18; i++)
            {
                var t = i / 36.0;
                predictor.Add(t, new Pose6Dof
                {
                    Yaw = Pose6Dof.NormalizeAngle((float)(170.0 + 180.0 * t)),
                });
            }

            Assert.IsTrue(predictor.TryPredict(0.5, out var predicted));
            Assert.AreEqual(-10f, predicted.Yaw, 0.1f);
        }

        [Test]
        public void PredictorHoldsLatestSampleWithoutEnoughHistory()
        {
            var predictor = new ViewportPredictor(0.5f);
            Assert.IsFalse(predictor.TryPredict(1.0, out _));
            predictor.Add(0, new Pose6Dof { X = 3f, Yaw = 45f });
            Assert.IsTrue(predictor.TryPredict(1.0, out var predicted));
            Assert.AreEqual(3f, predicted.X, 0.00001f);
            Assert.AreEqual(45f, predicted.Yaw, 0.00001f);
        }

        [Test]
        public void PredictorBoundsHistoryButKeepsTwoSamplesAfterAHitch()
        {
            var predictor = new ViewportPredictor(0.5f);
            for (var i = 0; i <= 72; i++)
                predictor.Add(i / 36.0, new Pose6Dof { X = i });
            Assert.AreEqual(19, predictor.SampleCount);

            predictor.Add(100.0, new Pose6Dof { X = 999f });
            Assert.AreEqual(2, predictor.SampleCount);
        }

        [Test]
        public void AngularPredictionErrorUsesShortestArc()
        {
            Assert.AreEqual(20f,
                ViewportPredictor.FeatureError(3, -170f, 170f), 0.0001f);
            Assert.AreEqual(-2f,
                ViewportPredictor.FeatureError(0, 1f, 3f), 0.0001f);
        }

        static ManifestObject Obj(float weight, params Representation[] reps) => new()
        { Weight = weight, Representations = new List<Representation>(reps) };
        static Representation Rep(string id, float bitrate, float quality) => new()
        { Id = id, Predicted = new Prediction { BitrateMbps = bitrate, Quality = quality } };
    }
}
