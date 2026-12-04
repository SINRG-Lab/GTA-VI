using System;
using UnityEngine;

namespace Vs4d.Quest
{
    /// <summary>
    /// All-files access on Android 11+.
    ///
    /// The decoded geometry cache is ~38 GB and takes ~20 minutes to rebuild, so
    /// it must not live in app-scoped storage: Android erases
    /// Application.persistentDataPath on uninstall. Writing outside the sandbox
    /// needs MANAGE_EXTERNAL_STORAGE, which is not a runtime permission - it is
    /// granted from a system settings screen, or over adb for a sideloaded
    /// build.
    /// </summary>
    public static class AndroidStorageAccess
    {
        // Reads the live package name so the hint stays correct on the
        // flat-screen build, which ships under a different identifier.
        public static string AdbGrantCommand =>
            $"adb shell appops set --uid {Application.identifier} "
            + "MANAGE_EXTERNAL_STORAGE allow";

        /// <summary>True when this build may write arbitrary shared-storage paths.</summary>
        public static bool HasAllFilesAccess()
        {
#if UNITY_ANDROID && !UNITY_EDITOR
            try
            {
                using var environment = new AndroidJavaClass("android.os.Environment");
                // Only exists on API 30+; below that legacy external storage
                // applies and direct paths already work.
                return environment.CallStatic<bool>("isExternalStorageManager");
            }
            catch (Exception error)
            {
                Debug.LogWarning($"Quest all-files access probe: {error.Message}");
                return false;
            }
#else
            return true;
#endif
        }

        /// <summary>
        /// Opens the system screen where the user toggles All-files access for
        /// this app. Returns false when the screen could not be opened, in which
        /// case the adb command is the fallback.
        /// </summary>
        public static bool RequestAllFilesAccess()
        {
#if UNITY_ANDROID && !UNITY_EDITOR
            try
            {
                using var player = new AndroidJavaClass("com.unity3d.player.UnityPlayer");
                using var activity = player.GetStatic<AndroidJavaObject>("currentActivity");
                var package = Application.identifier;
                using var uriClass = new AndroidJavaClass("android.net.Uri");
                using var uri = uriClass.CallStatic<AndroidJavaObject>("parse", "package:" + package);
                using var intent = new AndroidJavaObject("android.content.Intent",
                    "android.settings.MANAGE_APP_ALL_FILES_ACCESS_PERMISSION", uri);
                activity.Call("startActivity", intent);
                Debug.Log("Quest opened the All-files access settings screen. Enable it for "
                          + "this app, then relaunch so the geometry cache moves to shared storage.");
                return true;
            }
            catch (Exception error)
            {
                Debug.LogWarning($"Quest could not open the All-files access screen: "
                                 + $"{error.Message}. Grant it instead with: {AdbGrantCommand}");
                return false;
            }
#else
            return false;
#endif
        }
    }
}
