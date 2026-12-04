using System.Collections;
using System.Collections.Generic;
using UnityEngine;

// Predicted camera state
struct CameraState
{
    public float yaw;
    public float pitch;
    public float roll;
    public float x;
    public float y;
    public float z;
}
/// <summary>
/// Predicts the camera view with a simple linear regression.
/// </summary>
public class predict 
{
    #region Helper class
    class CamClass
    {
        public CameraState camdata = new CameraState();

        public void SetFromTransform(Transform t)
        {
            camdata.pitch = t.eulerAngles.x;
            camdata.yaw = t.eulerAngles.y;
            camdata.roll = t.eulerAngles.z;
            camdata.x = t.position.x;
            camdata.y = t.position.y;
            camdata.z = t.position.z;
        }
    }
    #endregion

    #region Parameters

    public GameObject cam;           // Viewing camera
    public GameObject void_cam;      // Predicted camera
    private int Max;                 // History-window size
    private int prewin;              // Prediction horizon
    private CameraState pre_cam;     // Predicted camera state
    Queue<CameraState> history = new Queue<CameraState>();   // State history
    CamClass new_cam = new CamClass();
    #endregion


    public predict()       
    {
        cam = GameObject.Find("myCamera"); 
        void_cam = GameObject.Find("voidCamera");

        prewin = 5;
        Max = 4; 
    }

    public void Exe_pre()
    {   
        // Sample the current state.
        new_cam.SetFromTransform(cam.transform);
        history.Enqueue(new_cam.camdata);

        if (history.Count >= Max)
        {
            history.Dequeue();
        }

        // Predict the future state.
        predict_1();

        // Apply it to the prediction camera.
        updateCam();
    }

    private void updateCam()
    {
        void_cam.transform.localEulerAngles = new Vector3(pre_cam.pitch, pre_cam.yaw, pre_cam.roll);
        void_cam.transform.localPosition = new Vector3(pre_cam.x, pre_cam.y, pre_cam.z);
    }


    private void predict_1()
    {
        CameraState[] his = history.ToArray();

        // Before the history window fills, use the newest sample.
        if (history.Count < Max)
        {
            pre_cam = his[history.Count - 1];
            return;
        }

        // Initialize shared and per-axis linear-regression terms.
        float a = 0;
        float b = 0;
        float[] c = new float[] { 0, 0, 0, 0, 0, 0 };
        float[] d = new float[] { 0, 0, 0, 0, 0, 0 };
        // Accumulate regression terms.
        for (int i = 0; i < Max; i++)
        {
            a += i * i;
            b += i;
        }
        for (int i = 0; i < Max; i++)
        {
            c[0] += i * his[i].x;
            c[1] += i * his[i].y;
            c[2] += i * his[i].z;
            c[3] += i * his[i].yaw;
            c[4] += i * his[i].pitch;
            c[5] += i * his[i].roll;
            d[0] += his[i].x;
            d[1] += his[i].y;
            d[2] += his[i].z;
            d[3] += his[i].yaw;
            d[4] += his[i].pitch;
            d[5] += his[i].roll;

        }

        // Solve the six regression lines.
        float[] k = new float[6];
        float[] t = new float[6];
        for (int i = 0; i < 6; i++)
        {
            k[i] = (c[i] * 3 - b * d[i]) / (a * 3 - b * b);
            t[i] = (a * d[i] - c[i] * b) / (a * 3 - b * b);
        }

        // Evaluate the prediction horizon.
        pre_cam.x = (Max + prewin) * k[0] + t[0];
        pre_cam.y = (Max + prewin) * k[1] + t[1];
        pre_cam.z = (Max + prewin) * k[2] + t[2];
        pre_cam.yaw = (Max + prewin) * k[3] + t[3];
        pre_cam.pitch = (Max + prewin) * k[4] + t[4];
        pre_cam.roll = (Max + prewin) * k[5] + t[5];
    }
}
