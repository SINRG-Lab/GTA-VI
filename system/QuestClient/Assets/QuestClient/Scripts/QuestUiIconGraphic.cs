using UnityEngine;
using UnityEngine.UI;

namespace Vs4d.Quest
{
    public enum QuestUiIconShape
    {
        Star,
        Check,
    }

    /// <summary>
    /// Resolution-independent questionnaire icons. Keeping these shapes out
    /// of the font avoids missing-glyph squares on device-specific TMP atlases.
    /// </summary>
    public sealed class QuestUiIconGraphic : MaskableGraphic
    {
        QuestUiIconShape shape;

        public QuestUiIconShape Shape
        {
            get => shape;
            set
            {
                if (shape == value) return;
                shape = value;
                SetVerticesDirty();
            }
        }

        protected override void OnPopulateMesh(VertexHelper vertices)
        {
            vertices.Clear();
            var rect = GetPixelAdjustedRect();
            if (shape == QuestUiIconShape.Star)
                AddStar(vertices, rect);
            else
                AddCheck(vertices, rect);
        }

        void AddStar(VertexHelper vertices, Rect rect)
        {
            var centre = rect.center;
            var outerRadius = Mathf.Min(rect.width, rect.height) * 0.48f;
            var innerRadius = outerRadius * 0.46f;
            vertices.AddVert(centre, color, Vector2.zero);
            for (var point = 0; point < 10; point++)
            {
                var angle = Mathf.PI * 0.5f + point * Mathf.PI / 5f;
                var radius = point % 2 == 0 ? outerRadius : innerRadius;
                vertices.AddVert(centre + new Vector2(Mathf.Cos(angle), Mathf.Sin(angle))
                    * radius, color, Vector2.zero);
            }
            for (var point = 0; point < 10; point++)
                vertices.AddTriangle(0, point + 1, (point + 1) % 10 + 1);
        }

        void AddCheck(VertexHelper vertices, Rect rect)
        {
            var centre = rect.center;
            var scale = Mathf.Min(rect.width, rect.height);
            AddBar(vertices, centre + new Vector2(-0.34f, 0.02f) * scale,
                centre + new Vector2(-0.1f, -0.23f) * scale, scale * 0.14f);
            AddBar(vertices, centre + new Vector2(-0.1f, -0.23f) * scale,
                centre + new Vector2(0.4f, 0.32f) * scale, scale * 0.14f);
        }

        void AddBar(VertexHelper vertices, Vector2 start, Vector2 end, float width)
        {
            var direction = (end - start).normalized;
            var normal = new Vector2(-direction.y, direction.x) * width * 0.5f;
            var first = vertices.currentVertCount;
            vertices.AddVert(start - normal, color, Vector2.zero);
            vertices.AddVert(start + normal, color, Vector2.zero);
            vertices.AddVert(end + normal, color, Vector2.zero);
            vertices.AddVert(end - normal, color, Vector2.zero);
            vertices.AddTriangle(first, first + 1, first + 2);
            vertices.AddTriangle(first, first + 2, first + 3);
        }
    }
}
