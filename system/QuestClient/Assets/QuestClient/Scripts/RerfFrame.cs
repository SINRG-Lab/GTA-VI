using System;
using System.IO;

namespace Vs4d.Quest
{
    // A wire frame contains the original ac_dc channel scans, not decoded voxels.
    // The upstream codec uses a JPEG luminance table on each 8x8 slice in
    // raster order. Eight consecutive slices form one 3-D transform block.
    public sealed class RerfFrame
    {
        public int Index, Blocks;
        public int[] BlockMap, Motion, Coefficients;
        public float[] Pca, Quality;

        sealed class Reader
        {
            public readonly byte[] Data;
            public int Pos, End;
            public Reader(byte[] bytes, int start, int length)
            {
                if (start < 0 || length < 0 || start > bytes.Length - length)
                    throw new InvalidDataException("Invalid ReRF frame extent");
                Data = bytes; Pos = start; End = start + length;
            }
            public void Need(int n)
            {
                if (n < 0 || n > End - Pos) throw new EndOfStreamException("Truncated ReRF data");
            }
            public int Byte() { Need(1); return Data[Pos++]; }
            public int Big16() => (Byte() << 8) | Byte();
            public int Int() { Need(4); Pos += 4; return BitConverter.ToInt32(Data, Pos - 4); }
            public int[] Mask(int count, out int active)
            {
                var result = new int[count];
                Need((count + 7) / 8);
                active = 0;
                for (int i = 0; i < count; ++i)
                    result[i] = (Data[Pos + i / 8] & (128 >> (i % 8))) == 0 ? -1 : active++;
                Pos += (count + 7) / 8;
                return result;
            }
        }

        sealed class Bits
        {
            readonly Reader input;
            uint buffer;
            int remaining;
            public Bits(Reader input) { this.input = input; }
            void FillByte()
            {
                int b = input.Byte();
                if (b == 255 && input.Byte() != 0) throw new InvalidDataException("ReRF entropy marker");
                buffer = (buffer << 8) | (uint)b;
                remaining += 8;
            }

            public int PeekByte()
            {
                if (remaining < 8)
                {
                    if (input.Pos == input.End) return -1;
                    FillByte();
                }
                return (int)(buffer >> (remaining - 8)) & 255;
            }

            public void Consume(int width) => remaining -= width;

            public int Read(int width)
            {
                while (remaining < width) FillByte();
                remaining -= width;
                return (int)(buffer >> remaining) & ((1 << width) - 1);
            }
            public int Signed(int width)
            {
                if (width == 0) return 0;
                int n = Read(width);
                return n < (1 << (width - 1)) ? n - ((1 << width) - 1) : n;
            }
        }

        sealed class Huffman
        {
            readonly int[] first = new int[17], end = new int[17], offset = new int[17];
            readonly byte[] symbols;
            readonly ushort[] prefix = new ushort[256];
            public Huffman(Reader r)
            {
                int code = 0, total = 0;
                for (int len = 1; len <= 16; len++)
                {
                    first[len] = code;
                    int count = r.Byte();
                    end[len] = code + count;
                    if (end[len] > (1 << len)) throw new InvalidDataException("Oversubscribed ReRF table");
                    offset[len] = total - code;
                    total += count;
                    code = end[len] << 1;
                }
                r.Need(total);
                symbols = new byte[total];
                Array.Copy(r.Data, r.Pos, symbols, 0, total);
                r.Pos += total;
                for (int len = 1; len <= 8; len++)
                {
                    int shift = 8 - len;
                    for (int value = first[len]; value < end[len]; value++)
                        for (int i = value << shift; i < (value + 1) << shift; i++)
                            prefix[i] = (ushort)((len << 8) | symbols[value + offset[len]]);
                }
            }
            public int Read(Bits bits)
            {
                int look = bits.PeekByte();
                if (look >= 0 && prefix[look] != 0)
                {
                    bits.Consume(prefix[look] >> 8);
                    return prefix[look] & 255;
                }
                int code = 0;
                for (int n = 1; n <= 16; n++)
                {
                    code = (code << 1) | bits.Read(1);
                    if (code >= first[n] && code < end[n]) return symbols[code + offset[n]];
                }
                throw new InvalidDataException("Invalid ReRF Huffman code");
            }
        }

        static void DecodeChannel(Reader r, int channel, int blocks, int[] packed)
        {
            if (r.Big16() != 0xffd8) throw new InvalidDataException("Invalid ReRF channel signature");
            Huffman dc = null, ac = null;
            while (true)
            {
                int marker = r.Big16(), size = r.Big16() - 2;
                r.Need(size);
                int next = r.Pos + size;
                if (marker == 0xffc4)
                {
                    while (r.Pos < next)
                    {
                        int id = r.Byte();
                        var table = new Huffman(r);
                        if (id == 0) dc = table;
                        if (id == 16) ac = table;
                    }
                    if (r.Pos != next) throw new InvalidDataException("Invalid ReRF Huffman header");
                }
                r.Pos = next;
                if (marker == 0xffda) break;
            }
            if (dc == null || ac == null) throw new InvalidDataException("Missing ReRF entropy tables");
            var bits = new Bits(r);
            int previous = 0;
            for (int block = 0; block < blocks; block++)
            {
                int start = (block * 13 + channel) * 512;
                for (int slice = 0; slice < 8; slice++, start += 64)
                {
                    previous += bits.Signed(dc.Read(bits));
                    packed[start / 2] = (ushort)previous;
                    for (int k = 1; k < 64;)
                    {
                        int symbol = ac.Read(bits);
                        if (symbol == 0) break;
                        if (symbol == 240) { k += 16; continue; }
                        k += symbol >> 4;
                        int amplitude = bits.Signed(symbol & 15);
                        // The reference decoder consumes runs past the final AC slot.
                        if (k >= 64) break;
                        int index = start + k++;
                        packed[index / 2] |= (ushort)amplitude << ((index & 1) * 16);
                    }
                }
            }
        }

        public static RerfFrame Decode(byte[] bytes, int start, int length, int index, int[] dims, int[] reuse = null)
        {
            var r = new Reader(bytes, start, length);
            if (r.Int() != 0x31465252 || r.Int() != index) throw new InvalidDataException("Wrong ReRF frame");
            int total = 1;
            foreach (int dim in dims)
            {
                if (r.Int() != dim || dim < 2 || dim > 512) throw new InvalidDataException("Wrong ReRF grid size");
                total = checked(total * ((dim + 7) / 8));
            }
            var f = new RerfFrame { Index = index, Blocks = r.Int(), Quality = new float[13], Pca = new float[144] };
            f.BlockMap = r.Mask(total, out var blocks);
            if (blocks != f.Blocks || blocks < 1 || blocks > 8192) throw new InvalidDataException("Invalid ReRF occupancy");
            f.Motion = new int[total * 2];
            if (index != 0)
            {
                var map = r.Mask(total, out _);
                for (int i = 0; i < total; i++)
                {
                    if (map[i] < 0) continue;
                    f.Motion[2 * i] = r.Int();
                    f.Motion[2 * i + 1] = r.Byte() | r.Byte() << 8;
                }
                r.Need(576);
                Buffer.BlockCopy(bytes, r.Pos, f.Pca, 0, 576);
                r.Pos += 576;
            }
            int words = checked(blocks * 13 * 256);
            if (reuse == null || reuse.Length < words)
                f.Coefficients = new int[words];
            else
            {
                f.Coefficients = reuse;
                Array.Clear(reuse, 0, words);
            }
            for (int c = 0; c < 13; c++)
            {
                int q = r.Byte(), n = r.Int();
                r.Need(n);
                if (q < 1 || q >= 100) throw new InvalidDataException("Unsupported ReRF quantizer");
                f.Quality[c] = (q < 50 ? 5000f / q : 200f - 2 * q) / 100f;
                DecodeChannel(new Reader(bytes, r.Pos, n), c, blocks, f.Coefficients);
                r.Pos += n;
            }
            if (r.Pos != r.End) throw new InvalidDataException("Unexpected ReRF frame tail");
            return f;
        }
    }
}
