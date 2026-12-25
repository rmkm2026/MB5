#include <JuceHeader.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>

namespace mb5
{
static constexpr double kPi    = 3.14159265358979323846;
static constexpr double kTwoPi = 6.28318530717958647692;
static constexpr double kInvSqrt2 = 0.70710678118654752440;
static constexpr int    kFftOrder = 11;
static constexpr int    kFftSize  = 1 << kFftOrder; // 2048
static constexpr int    kRingSize = 4096;
static constexpr int    kRingMask = kRingSize - 1;
static constexpr int    kHistSize = 256;
static constexpr int    kNumBands = 5;

inline float dbToLin (float db) { return db <= -96.0f ? 0.0f : std::pow (10.0f, db * 0.05f); }
inline float linToDb (float lin) { return lin <= 1.0e-5f ? -100.0f : 20.0f * std::log10 (lin); }
inline float clampf  (float v, float lo, float hi) { return std::max (lo, std::min (hi, v)); }

inline float gainComputer (float lvlDb, float thrDb, float ratio, float kneeDb)
{
    if (ratio <= 1.001f) return 0.0f;
    const float slope = (1.0f / ratio) - 1.0f;
    const float diff  = lvlDb - thrDb;
    if (kneeDb <= 0.01f) return diff > 0.0f ? slope * diff : 0.0f;
    if (2.0f * diff < -kneeDb) return 0.0f;
    if (2.0f * std::abs (diff) <= kneeDb)
    {
        const float t = diff + 0.5f * kneeDb;
        return slope * (t * t) / (2.0f * kneeDb);
    }
    return slope * diff;
}

inline double lr4LpMag (double f, double fc)
{
    const double r = f / std::max (1.0, fc);
    const double r2 = r * r;
    return 1.0 / (1.0 + r2 * r2);
}

inline double lr4HpMag (double f, double fc)
{
    const double r = f / std::max (1.0, fc);
    const double r2 = r * r;
    const double r4 = r2 * r2;
    return r4 / (1.0 + r4);
}

inline double bandMagLR4 (int band, double f, const double fc[4])
{
    if (band == 0) return lr4LpMag (f, fc[0]);
    if (band == 1) return lr4HpMag (f, fc[0]) * lr4LpMag (f, fc[1]);
    if (band == 2) return lr4HpMag (f, fc[1]) * lr4LpMag (f, fc[2]);
    if (band == 3) return lr4HpMag (f, fc[2]) * lr4LpMag (f, fc[3]);
    return lr4HpMag (f, fc[3]);
}

inline juce::String bandId (int b, const char* name) { return "b" + juce::String (b) + "_" + name; }

// ---------- Biquad (Direct Form II Transposed) ----------
struct Biquad
{
    float b0 = 1.0f, b1 = 0.0f, b2 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    float z1 = 0.0f, z2 = 0.0f;

    void reset() { z1 = 0.0f; z2 = 0.0f; }

    inline float process (float x)
    {
        const float y = b0 * x + z1;
        z1 = b1 * x - a1 * y + z2;
        z2 = b2 * x - a2 * y;
        return y;
    }

    void setLowPass (double sr, double freq, double q = kInvSqrt2)
    {
        const double f  = std::max (15.0, std::min (sr * 0.45, freq));
        const double w0 = kTwoPi * f / sr;
        const double cw = std::cos (w0), sw = std::sin (w0);
        const double al = sw / (2.0 * q);
        const double inv = 1.0 / (1.0 + al);
        b0 = (float) (((1.0 - cw) * 0.5) * inv);
        b1 = (float) ((1.0 - cw) * inv);
        b2 = b0;
        a1 = (float) ((-2.0 * cw) * inv);
        a2 = (float) ((1.0 - al) * inv);
    }

    void setHighPass (double sr, double freq, double q = kInvSqrt2)
    {
        const double f  = std::max (15.0, std::min (sr * 0.45, freq));
        const double w0 = kTwoPi * f / sr;
        const double cw = std::cos (w0), sw = std::sin (w0);
        const double al = sw / (2.0 * q);
        const double inv = 1.0 / (1.0 + al);
        b0 = (float) (((1.0 + cw) * 0.5) * inv);
        b1 = (float) (-(1.0 + cw) * inv);
        b2 = b0;
        a1 = (float) ((-2.0 * cw) * inv);
        a2 = (float) ((1.0 - al) * inv);
    }

    void setAllPass (double sr, double freq, double q = kInvSqrt2)
    {
        const double f  = std::max (15.0, std::min (sr * 0.45, freq));
        const double w0 = kTwoPi * f / sr;
        const double cw = std::cos (w0), sw = std::sin (w0);
        const double al = sw / (2.0 * q);
        const double inv = 1.0 / (1.0 + al);
        b0 = (float) ((1.0 - al) * inv);
        b1 = (float) ((-2.0 * cw) * inv);
        b2 = (float) ((1.0 + al) * inv);
        a1 = b1;
        a2 = b0;
    }

    void setHighShelf (double sr, double freq, double q, double gainDb)
    {
        const double A  = std::pow (10.0, gainDb / 40.0);
        const double f  = std::max (20.0, std::min (sr * 0.45, freq));
        const double w0 = kTwoPi * f / sr;
        const double cw = std::cos (w0), sw = std::sin (w0);
        const double al = sw / (2.0 * q);
        const double sa = 2.0 * std::sqrt (A) * al;
        const double inv = 1.0 / ((A + 1.0) - (A - 1.0) * cw + sa);
        b0 = (float) (A * ((A + 1.0) + (A - 1.0) * cw + sa) * inv);
        b1 = (float) (-2.0 * A * ((A - 1.0) + (A + 1.0) * cw) * inv);
        b2 = (float) (A * ((A + 1.0) + (A - 1.0) * cw - sa) * inv);
        a1 = (float) (2.0 * ((A - 1.0) - (A + 1.0) * cw) * inv);
        a2 = (float) (((A + 1.0) - (A - 1.0) * cw - sa) * inv);
    }
};

struct LR4
{
    Biquad s1, s2;
    void reset() { s1.reset(); s2.reset(); }
    void setLP (double sr, double f) { s1.setLowPass (sr, f); s2.setLowPass (sr, f); }
    void setHP (double sr, double f) { s1.setHighPass (sr, f); s2.setHighPass (sr, f); }
    inline float process (float x) { return s2.process (s1.process (x)); }
};

// 5-band phase-coherent LR4 crossover: sum == AP0 * AP1 * AP2 * AP3 (0.00 dB flat)
struct Xover5
{
    LR4 lp0, hp0, lp1, hp1, lp2, hp2, lp3, hp3;
    Biquad ap3L, ap0B2, ap1B3, ap0B3, ap1B4, ap0B4;
    Biquad dry0, dry1, dry2, dry3;

    void reset()
    {
        lp0.reset(); hp0.reset(); lp1.reset(); hp1.reset();
        lp2.reset(); hp2.reset(); lp3.reset(); hp3.reset();
        ap3L.reset(); ap0B2.reset(); ap1B3.reset(); ap0B3.reset(); ap1B4.reset(); ap0B4.reset();
        dry0.reset(); dry1.reset(); dry2.reset(); dry3.reset();
    }

    void setFreqs (double sr, const double fc[4])
    {
        lp0.setLP (sr, fc[0]); hp0.setHP (sr, fc[0]);
        lp1.setLP (sr, fc[1]); hp1.setHP (sr, fc[1]);
        lp2.setLP (sr, fc[2]); hp2.setHP (sr, fc[2]);
        lp3.setLP (sr, fc[3]); hp3.setHP (sr, fc[3]);
        ap3L.setAllPass (sr, fc[3]);
        ap0B2.setAllPass (sr, fc[0]);
        ap1B3.setAllPass (sr, fc[1]); ap0B3.setAllPass (sr, fc[0]);
        ap1B4.setAllPass (sr, fc[1]); ap0B4.setAllPass (sr, fc[0]);
        dry0.setAllPass (sr, fc[0]); dry1.setAllPass (sr, fc[1]);
        dry2.setAllPass (sr, fc[2]); dry3.setAllPass (sr, fc[3]);
    }

    inline void split (float x, float out[5])
    {
        const float x2L = lp2.process (x);
        const float x2H = hp2.process (x);
        const float x2La3 = ap3L.process (x2L);
        const float b3r = lp3.process (x2H);
        const float b4r = hp3.process (x2H);
        const float x01 = lp1.process (x2La3);
        out[2] = ap0B2.process (hp1.process (x2La3));
        out[0] = lp0.process (x01);
        out[1] = hp0.process (x01);
        out[3] = ap0B3.process (ap1B3.process (b3r));
        out[4] = ap0B4.process (ap1B4.process (b4r));
    }

    inline float alignDry (float x)
    {
        return dry3.process (dry2.process (dry1.process (dry0.process (x))));
    }
};

// Lightweight K-weighted LUFS meter (M / S / gated I)
struct LufsMeter
{
    static constexpr int kBins = 1000; // -70.0 .. +29.9 LUFS (0.1 dB step)
    Biquad hsL, hpL, hsR, hpR;
    double alphaM = 0.001, alphaS = 0.0001;
    double powM = 0.0, powS = 0.0;
    double blkSum = 0.0;
    int blkCount = 0, blkLen = 4800;
    std::array<uint32_t, kBins> hist {};
    double lufsI = -70.0;

    void prepare (double sr)
    {
        hsL.setHighShelf (sr, 1681.97445, 0.7071752, 3.9998438);
        hpL.setHighPass  (sr, 38.1354709, 0.5003270);
        hsR.setHighShelf (sr, 1681.97445, 0.7071752, 3.9998438);
        hpR.setHighPass  (sr, 38.1354709, 0.5003270);
        alphaM = 1.0 - std::exp (-1.0 / (sr * 0.400));
        alphaS = 1.0 - std::exp (-1.0 / (sr * 3.000));
        blkLen = std::max (128, (int) (sr * 0.100));
        resetIntegrated();
        powM = powS = 0.0;
        hsL.reset(); hpL.reset(); hsR.reset(); hpR.reset();
    }

    void resetIntegrated()
    {
        hist.fill (0);
        blkSum = 0.0;
        blkCount = 0;
        lufsI = -70.0;
    }

    inline void push (float l, float r)
    {
        const float kl = hpL.process (hsL.process (l));
        const float kr = hpR.process (hsR.process (r));
        const double p = (double) kl * kl + (double) kr * kr;
        powM += alphaM * (p - powM);
        powS += alphaS * (p - powS);
        blkSum += p;
        if (++blkCount >= blkLen)
        {
            const double mean = blkSum / (double) blkLen;
            blkSum = 0.0;
            blkCount = 0;
            const double lk = -0.691 + 10.0 * std::log10 (std::max (1.0e-12, mean));
            if (lk > -70.0)
            {
                const int bin = juce::jlimit (0, kBins - 1, (int) std::floor ((lk + 70.0) * 10.0));
                hist[(size_t) bin]++;
                double totP = 0.0; uint64_t totN = 0;
                for (int i = 0; i < kBins; ++i)
                {
                    if (hist[(size_t) i] == 0) continue;
                    const double bDb = -70.0 + (i + 0.5) * 0.1;
                    totP += hist[(size_t) i] * std::pow (10.0, (bDb + 0.691) * 0.1);
                    totN += hist[(size_t) i];
                }
                if (totN > 0)
                {
                    const double relGate = (-0.691 + 10.0 * std::log10 (totP / (double) totN)) - 10.0;
                    const int gBin = juce::jlimit (0, kBins - 1, (int) std::floor ((relGate + 70.0) * 10.0));
                    double gP = 0.0; uint64_t gN = 0;
                    for (int i = gBin; i < kBins; ++i)
                    {
                        if (hist[(size_t) i] == 0) continue;
                        const double bDb = -70.0 + (i + 0.5) * 0.1;
                        gP += hist[(size_t) i] * std::pow (10.0, (bDb + 0.691) * 0.1);
                        gN += hist[(size_t) i];
                    }
                    if (gN > 0) lufsI = -0.691 + 10.0 * std::log10 (gP / (double) gN);
                }
            }
        }
    }

    float getM() const { return (float) (-0.691 + 10.0 * std::log10 (std::max (1.0e-10, powM))); }
    float getS() const { return (float) (-0.691 + 10.0 * std::log10 (std::max (1.0e-10, powS))); }
    float getI() const { return (float) lufsI; }
};

struct HistPoint
{
    float inDb = -60.0f;
    float grDb = 0.0f;
};

struct ParamPtrs
{
    std::atomic<float>* bypass = nullptr, *delta = nullptr, *deltaMode = nullptr;
    std::atomic<float>* linkThresh = nullptr, *tcr = nullptr, *rmsWin = nullptr;
    std::atomic<float>* inMeterMode = nullptr, *outMeterMode = nullptr;
    std::atomic<float>* xover[4] {};
    std::atomic<float>* inOn = nullptr, *inAuto = nullptr, *inThresh = nullptr, *inTarget = nullptr;
    std::atomic<float>* inRatio = nullptr, *inAtk = nullptr, *inRel = nullptr, *inGain = nullptr;
    std::atomic<float>* outCompOn = nullptr, *outLimitOn = nullptr, *outMatch = nullptr;
    std::atomic<float>* outThresh = nullptr, *outRatio = nullptr, *outAtk = nullptr, *outRel = nullptr;
    std::atomic<float>* outCeil = nullptr, *outGain = nullptr;
    std::atomic<float>* bThresh[5] {}, *bRatio[5] {}, *bKnee[5] {}, *bType[5] {};
    std::atomic<float>* bGain[5] {}, *bAtk[5] {}, *bRel[5] {}, *bSolo[5] {}, *bByp[5] {};
};

} // namespace mb5

class MB5Editor;

class MB5Processor : public juce::AudioProcessor
{
public:
    MB5Processor()
        : AudioProcessor (BusesProperties()
              .withInput  ("Input",  juce::AudioChannelSet::stereo(), true)
              .withOutput ("Output", juce::AudioChannelSet::stereo(), true)),
          apvts (*this, &undoManager, "MB5_STATE", createParameterLayout())
    {
        bindParamPtrs();
        auto defTree = apvts.copyState();
        for (int i = 0; i < 4; ++i) slots[i] = defTree.createCopy();
        getPresetFolder().createDirectory();
    }

    ~MB5Processor() override = default;

    static juce::AudioProcessorValueTreeState::ParameterLayout createParameterLayout()
    {
        using APF = juce::AudioParameterFloat;
        using APB = juce::AudioParameterBool;
        using APC = juce::AudioParameterChoice;
        using PID = juce::ParameterID;
        juce::AudioProcessorValueTreeState::ParameterLayout lay;

        auto skew = [] (float lo, float hi, float step, float sk) {
            juce::NormalisableRange<float> r (lo, hi, step);
            r.skew = sk;
            return r;
        };

        lay.add (std::make_unique<APB> (PID ("bypass", 1), "Bypass", false));
        lay.add (std::make_unique<APB> (PID ("delta", 1), "Delta", false));
        lay.add (std::make_unique<APC> (PID ("deltaMode", 1), "Delta Mode", juce::StringArray { "RMS", "LUFS" }, 0));
        lay.add (std::make_unique<APB> (PID ("linkThresh", 1), "Link Threshold", true));
        lay.add (std::make_unique<APB> (PID ("tcr", 1), "TCR", true));
        lay.add (std::make_unique<APF> (PID ("rmsWin", 1), "RMS Window", skew (10.0f, 500.0f, 1.0f, 0.5f), 100.0f));
        lay.add (std::make_unique<APC> (PID ("inMeterMode", 1), "In Meter Mode", juce::StringArray { "RMS", "LUFS-M" }, 0));
        lay.add (std::make_unique<APC> (PID ("outMeterMode", 1), "Out Meter Mode", juce::StringArray { "RMS", "LUFS-M" }, 0));

        lay.add (std::make_unique<APF> (PID ("xover0", 1), "Low Crossover", skew (30.0f, 300.0f, 1.0f, 0.45f), 80.0f));
        lay.add (std::make_unique<APF> (PID ("xover1", 1), "LowMid Crossover", skew (120.0f, 1200.0f, 1.0f, 0.45f), 324.0f));
        lay.add (std::make_unique<APF> (PID ("xover2", 1), "HighMid Crossover", skew (600.0f, 5000.0f, 1.0f, 0.45f), 1262.0f));
        lay.add (std::make_unique<APF> (PID ("xover3", 1), "High Crossover", skew (2000.0f, 14000.0f, 1.0f, 0.45f), 5024.0f));

        lay.add (std::make_unique<APB> (PID ("inOn", 1), "Input Comp On", false));
        lay.add (std::make_unique<APB> (PID ("inAuto", 1), "Input Auto", true));
        lay.add (std::make_unique<APF> (PID ("inThresh", 1), "Input Thresh", juce::NormalisableRange<float> (-60.0f, 0.0f, 0.1f), -18.0f));
        lay.add (std::make_unique<APF> (PID ("inTarget", 1), "Input Target", juce::NormalisableRange<float> (-48.0f, -6.0f, 0.1f), -18.0f));
        lay.add (std::make_unique<APF> (PID ("inRatio", 1), "Input Ratio", skew (1.0f, 20.0f, 0.1f, 0.5f), 2.5f));
        lay.add (std::make_unique<APF> (PID ("inAtk", 1), "Input Attack", skew (1.0f, 200.0f, 0.1f, 0.45f), 25.0f));
        lay.add (std::make_unique<APF> (PID ("inRel", 1), "Input Release", skew (20.0f, 1000.0f, 1.0f, 0.45f), 250.0f));
        lay.add (std::make_unique<APF> (PID ("inGain", 1), "Input Gain", juce::NormalisableRange<float> (-24.0f, 24.0f, 0.1f), 0.0f));

        const float dThr[5] = { -12.0f, -15.5f, -18.0f, -14.5f, -10.0f };
        const float dRat[5] = { 2.0f, 2.8f, 2.0f, 2.0f, 2.0f };
        const float dKn[5]  = { 10.0f, 12.0f, 10.0f, 10.0f, 10.0f };
        for (int i = 0; i < 5; ++i)
        {
            const juce::String p = "Band " + juce::String (i + 1) + " ";
            lay.add (std::make_unique<APF> (PID (mb5::bandId (i, "thresh"), 1), p + "Thresh", juce::NormalisableRange<float> (-60.0f, 0.0f, 0.1f), dThr[i]));
            lay.add (std::make_unique<APF> (PID (mb5::bandId (i, "ratio"), 1),  p + "Ratio",  skew (1.0f, 20.0f, 0.1f, 0.5f), dRat[i]));
            lay.add (std::make_unique<APF> (PID (mb5::bandId (i, "knee"), 1),   p + "Knee",   juce::NormalisableRange<float> (0.0f, 24.0f, 0.5f), dKn[i]));
            lay.add (std::make_unique<APC> (PID (mb5::bandId (i, "type"), 1),   p + "Type",   juce::StringArray { "RMS", "Peak", "Opto" }, 0));
            lay.add (std::make_unique<APF> (PID (mb5::bandId (i, "gain"), 1),   p + "Gain",   juce::NormalisableRange<float> (-24.0f, 24.0f, 0.1f), 0.0f));
            lay.add (std::make_unique<APF> (PID (mb5::bandId (i, "atk"), 1),    p + "Attack", skew (0.1f, 200.0f, 0.1f, 0.45f), 15.0f));
            lay.add (std::make_unique<APF> (PID (mb5::bandId (i, "rel"), 1),    p + "Release", skew (10.0f, 2000.0f, 1.0f, 0.45f), 200.0f));
            lay.add (std::make_unique<APB> (PID (mb5::bandId (i, "solo"), 1),   p + "Solo",   false));
            lay.add (std::make_unique<APB> (PID (mb5::bandId (i, "byp"), 1),    p + "Bypass", false));
        }

        lay.add (std::make_unique<APB> (PID ("outCompOn", 1), "Output Comp On", false));
        lay.add (std::make_unique<APB> (PID ("outLimitOn", 1), "Output Limit On", true));
        lay.add (std::make_unique<APB> (PID ("outMatch", 1), "Output Match", false));
        lay.add (std::make_unique<APF> (PID ("outThresh", 1), "Output Thresh", juce::NormalisableRange<float> (-60.0f, 0.0f, 0.1f), -12.0f));
        lay.add (std::make_unique<APF> (PID ("outRatio", 1), "Output Ratio", skew (1.0f, 20.0f, 0.1f, 0.5f), 2.0f));
        lay.add (std::make_unique<APF> (PID ("outAtk", 1), "Output Attack", skew (0.1f, 200.0f, 0.1f, 0.45f), 20.0f));
        lay.add (std::make_unique<APF> (PID ("outRel", 1), "Output Release", skew (10.0f, 2000.0f, 1.0f, 0.45f), 180.0f));
        lay.add (std::make_unique<APF> (PID ("outCeil", 1), "Output Ceiling", juce::NormalisableRange<float> (-12.0f, 0.0f, 0.1f), -1.0f));
        lay.add (std::make_unique<APF> (PID ("outGain", 1), "Output Gain", juce::NormalisableRange<float> (-24.0f, 24.0f, 0.1f), 0.0f));
        return lay;
    }

    void prepareToPlay (double sampleRate, int) override
    {
        sr = std::max (8000.0, sampleRate);
        currentSrHz.store ((float) sr, std::memory_order_relaxed);
        xoverL.reset(); xoverR.reset();
        updateXoverCoeffs (true);
        lufsIn.prepare (sr);
        lufsOut.prepare (sr);
        inRmsSqL = inRmsSqR = outRmsSqL = outRmsSqR = 0.0;
        inDetSq = outDetSq = 0.0;
        inCompEnvDb = outCompEnvDb = 0.0f;
        limEnv = 1.0f;
        matchGainDb = 0.0f;
        matchInSq = matchOutSq = 0.0;
        for (int b = 0; b < 5; ++b)
        {
            bDetSq[b] = bRmsSqL[b] = bRmsSqR[b] = 0.0;
            bEnvDb[b] = 0.0f;
        }
        prevOutL = prevOutR = 0.0f;
        histCounter = 0;
        histStep = std::max (64, (int) (sr / 50.0));
    }

    void releaseResources() override {}

    bool isBusesLayoutSupported (const BusesLayout& layouts) const override
    {
        const auto in  = layouts.getMainInputChannelSet();
        const auto out = layouts.getMainOutputChannelSet();
        return (in == juce::AudioChannelSet::stereo() || in == juce::AudioChannelSet::mono()) && out == in;
    }

    void processBlock (juce::AudioBuffer<float>& buffer, juce::MidiBuffer&) override
    {
        juce::ScopedNoDenormals noDenormals;
        const int numCh = buffer.getNumChannels();
        const int numS  = buffer.getNumSamples();
        if (numCh == 0 || numS == 0) return;
        if (pp.bypass == nullptr || pp.delta == nullptr || pp.tcr == nullptr || pp.rmsWin == nullptr) return;

        auto* chL = buffer.getWritePointer (0);
        auto* chR = numCh > 1 ? buffer.getWritePointer (1) : nullptr;

        const bool isBypass = pp.bypass->load() > 0.5f;
        const bool isDelta  = pp.delta->load() > 0.5f;
        const bool useTcr   = pp.tcr->load() > 0.5f;
        const float rmsWinS = mb5::clampf (pp.rmsWin->load(), 10.0f, 500.0f) * 0.001f;
        const float alphaDet = 1.0f - std::exp (-1.0f / (float) (sr * rmsWinS));
        const float alphaMeter = 1.0f - std::exp (-1.0f / (float) (sr * 0.300));
        const float alphaInLvl = 1.0f - std::exp (-1.0f / (float) (sr * 0.200));

        const bool inOn   = pp.inOn->load() > 0.5f;
        const bool inAuto = pp.inAuto->load() > 0.5f;
        const float inThr = pp.inThresh->load();
        const float inTgt = pp.inTarget->load();
        const float inRat = pp.inRatio->load();
        const float inAtkC = 1.0f - std::exp (-1.0f / (float) (sr * std::max (0.0005f, pp.inAtk->load() * 0.001f)));
        const float inRelC = 1.0f - std::exp (-1.0f / (float) (sr * std::max (0.005f,  pp.inRel->load() * 0.001f)));
        const float inTrimLin = mb5::dbToLin (pp.inGain->load());

        const bool outCompOn  = pp.outCompOn->load() > 0.5f;
        const bool outLimitOn = pp.outLimitOn->load() > 0.5f;
        const bool outMatchOn = pp.outMatch->load() > 0.5f;
        const float outThr    = pp.outThresh->load();
        const float outRat    = pp.outRatio->load();
        const float outAtkC   = 1.0f - std::exp (-1.0f / (float) (sr * std::max (0.0001f, pp.outAtk->load() * 0.001f)));
        const float outRelC   = 1.0f - std::exp (-1.0f / (float) (sr * std::max (0.005f,  pp.outRel->load() * 0.001f)));
        const float outCeilLin = mb5::dbToLin (pp.outCeil->load());
        const float outGainLin = mb5::dbToLin (pp.outGain->load());
        const float limRelC   = 1.0f - std::exp (-1.0f / (float) (sr * 0.060));

        updateXoverCoeffs (false);

        float bThr[5], bRat[5], bKn[5], bGainLin[5], bAtkC[5], bRelC[5];
        int bType[5]; bool bSolo[5], bByp[5];
        bool anySolo = false;
        for (int b = 0; b < 5; ++b)
        {
            bThr[b] = pp.bThresh[b]->load();
            bRat[b] = pp.bRatio[b]->load();
            bKn[b]  = pp.bKnee[b]->load();
            bType[b] = (int) std::round (pp.bType[b]->load());
            bGainLin[b] = mb5::dbToLin (pp.bGain[b]->load());
            bAtkC[b] = 1.0f - std::exp (-1.0f / (float) (sr * std::max (0.0001f, pp.bAtk[b]->load() * 0.001f)));
            bRelC[b] = 1.0f - std::exp (-1.0f / (float) (sr * std::max (0.005f,  pp.bRel[b]->load() * 0.001f)));
            bSolo[b] = pp.bSolo[b]->load() > 0.5f;
            bByp[b]  = pp.bByp[b]->load() > 0.5f;
            anySolo = anySolo || bSolo[b];
        }

        const bool drawUi = uiActive.load (std::memory_order_relaxed);
        int wp = fftWritePos.load (std::memory_order_relaxed);

        float blkInPkL = 0.0f, blkInPkR = 0.0f, blkOutPkL = 0.0f, blkOutPkR = 0.0f, blkTruePk = 0.0f;
        float blkInDetPk = 0.0f, blkOutDetPk = 0.0f;
        float blkBPkL[5] {}, blkBPkR[5] {}, blkBDetPk[5] {};
        float blkInGrMin = 0.0f, blkOutGrMin = 0.0f, blkBGrMin[5] {};

        for (int i = 0; i < numS; ++i)
        {
            const float rawL = chL[i];
            const float rawR = chR ? chR[i] : rawL;
            const float dryMono = 0.5f * (rawL + rawR);

            blkInPkL = std::max (blkInPkL, std::abs (rawL));
            blkInPkR = std::max (blkInPkR, std::abs (rawR));
            inRmsSqL += alphaMeter * ((double) rawL * rawL - inRmsSqL);
            inRmsSqR += alphaMeter * ((double) rawR * rawR - inRmsSqR);
            lufsIn.push (rawL, rawR);

            if (drawUi) fftPre[(size_t) wp] = dryMono;

            const float alignedDryL = xoverL.alignDry (rawL);
            const float alignedDryR = xoverR.alignDry (rawR);

            // Input stage (trim + optional RMS leveler / compressor)
            float xL = rawL * inTrimLin;
            float xR = rawR * inTrimLin;
            const float inSq = 0.5f * (xL * xL + xR * xR);
            inDetSq += (inAuto ? alphaInLvl : alphaDet) * ((double) inSq - inDetSq);
            const float inDetDb = mb5::linToDb ((float) std::sqrt (std::max (0.0, inDetSq)));
            const float inPkAbs = std::max (std::abs (xL), std::abs (xR));
            blkInDetPk = std::max (blkInDetPk, inPkAbs);

            float inGr = 0.0f;
            if (inOn && !isBypass)
            {
                float targetGr = 0.0f;
                if (inAuto)
                {
                    if (inDetDb > -50.0f)
                    {
                        const float strength = 1.0f - (1.0f / std::max (1.001f, inRat));
                        targetGr = mb5::clampf ((inTgt - inDetDb) * strength, -12.0f, 12.0f);
                    }
                    else
                    {
                        targetGr = inCompEnvDb; // noise-floor freeze
                    }
                }
                else
                {
                    targetGr = mb5::gainComputer (inDetDb, inThr, inRat, 8.0f);
                }
                const float c = (std::abs (targetGr) > std::abs (inCompEnvDb)) ? inAtkC : inRelC;
                inCompEnvDb += c * (targetGr - inCompEnvDb);
                inGr = inCompEnvDb;
                const float g = mb5::dbToLin (inGr);
                xL *= g; xR *= g;
                // Gentle safety peak guard before crossover
                if (inAuto)
                {
                    auto guard = [] (float v) { return std::abs (v) > 0.90f ? std::copysign (0.90f + 0.09f * std::tanh ((std::abs (v) - 0.90f) / 0.09f), v) : v; };
                    xL = guard (xL); xR = guard (xR);
                }
            }
            else
            {
                inCompEnvDb += inRelC * (0.0f - inCompEnvDb);
            }
            if (std::abs (inGr) > std::abs (blkInGrMin)) blkInGrMin = inGr;

            // 5-band split
            float bL[5], bR[5];
            xoverL.split (xL, bL);
            xoverR.split (xR, bR);

            float sumL = 0.0f, sumR = 0.0f;
            for (int b = 0; b < 5; ++b)
            {
                const float sL = bL[b], sR = bR[b];
                const float bAbs = std::max (std::abs (sL), std::abs (sR));
                bRmsSqL[b] += alphaMeter * ((double) sL * sL - bRmsSqL[b]);
                bRmsSqR[b] += alphaMeter * ((double) sR * sR - bRmsSqR[b]);
                blkBPkL[b] = std::max (blkBPkL[b], std::abs (sL));
                blkBPkR[b] = std::max (blkBPkR[b], std::abs (sR));
                blkBDetPk[b] = std::max (blkBDetPk[b], bAbs);

                const float sq = 0.5f * (sL * sL + sR * sR);
                bDetSq[b] += alphaDet * ((double) sq - bDetSq[b]);
                float detDb = (bType[b] == 1)
                    ? mb5::linToDb (bAbs)
                    : mb5::linToDb ((float) std::sqrt (std::max (0.0, bDetSq[b])));

                float grTarget = (!bByp[b] && !isBypass) ? mb5::gainComputer (detDb, bThr[b], bRat[b], bKn[b]) : 0.0f;
                float rC = bRelC[b];
                if (bType[b] == 2) rC *= 0.65f; // Opto slower release
                if (useTcr && grTarget > bEnvDb[b])
                {
                    const float crest = mb5::clampf (mb5::linToDb (bAbs) - detDb, 0.0f, 18.0f);
                    rC *= (1.0f + 0.08f * crest);
                    rC = std::min (0.2f, rC);
                }
                const float coeff = (grTarget < bEnvDb[b]) ? bAtkC[b] : rC;
                bEnvDb[b] += coeff * (grTarget - bEnvDb[b]);
                if (bEnvDb[b] < blkBGrMin[b]) blkBGrMin[b] = bEnvDb[b];

                float pL = sL, pR = sR;
                if (!bByp[b] && !isBypass)
                {
                    const float g = mb5::dbToLin (bEnvDb[b]) * bGainLin[b];
                    pL *= g; pR *= g;
                }
                if (!anySolo || bSolo[b])
                {
                    sumL += pL; sumR += pR;
                }
            }

            // Output match + compressor + limiter + gain
            const float preMatchSq = 0.5f * (sumL * sumL + sumR * sumR);
            matchInSq  += alphaInLvl * ((double) (rawL * rawL + rawR * rawR) * 0.5 - matchInSq);
            matchOutSq += alphaInLvl * ((double) preMatchSq - matchOutSq);
            if (outMatchOn && !isBypass)
            {
                const float inM  = mb5::linToDb ((float) std::sqrt (std::max (0.0, matchInSq)));
                const float outM = mb5::linToDb ((float) std::sqrt (std::max (0.0, matchOutSq)));
                if (inM > -50.0f && outM > -55.0f)
                {
                    const float want = mb5::clampf (inM - outM, -18.0f, 18.0f);
                    matchGainDb += 0.0005f * (want - matchGainDb);
                }
            }
            else matchGainDb += 0.002f * (0.0f - matchGainDb);
            const float mg = mb5::dbToLin (matchGainDb);
            sumL *= mg; sumR *= mg;

            const float outSq = 0.5f * (sumL * sumL + sumR * sumR);
            outDetSq += alphaDet * ((double) outSq - outDetSq);
            const float outDetDb = mb5::linToDb ((float) std::sqrt (std::max (0.0, outDetSq)));
            const float outAbsPre = std::max (std::abs (sumL), std::abs (sumR));
            blkOutDetPk = std::max (blkOutDetPk, outAbsPre);

            float outGr = 0.0f;
            if (outCompOn && !isBypass)
            {
                const float tg = mb5::gainComputer (outDetDb, outThr, outRat, 6.0f);
                outCompEnvDb += ((tg < outCompEnvDb) ? outAtkC : outRelC) * (tg - outCompEnvDb);
                const float g = mb5::dbToLin (outCompEnvDb);
                sumL *= g; sumR *= g;
                outGr += outCompEnvDb;
            }
            else outCompEnvDb += outRelC * (0.0f - outCompEnvDb);

            sumL *= outGainLin; sumR *= outGainLin;

            if (outLimitOn && !isBypass)
            {
                const float pk = std::max (std::abs (sumL), std::abs (sumR));
                const float targetLim = pk > outCeilLin ? (outCeilLin / pk) : 1.0f;
                limEnv = targetLim < limEnv ? targetLim : (limEnv + limRelC * (1.0f - limEnv));
                sumL *= limEnv; sumR *= limEnv;
                outGr += mb5::linToDb (std::max (1.0e-4f, limEnv));
            }
            else limEnv += limRelC * (1.0f - limEnv);
            if (outGr < blkOutGrMin) blkOutGrMin = outGr;

            float finalL = sumL, finalR = sumR;
            if (isBypass)
            {
                finalL = rawL; finalR = rawR;
            }
            else if (isDelta)
            {
                finalL = sumL - alignedDryL;
                finalR = sumR - alignedDryR;
            }

            chL[i] = finalL;
            if (chR) chR[i] = finalR;

            blkOutPkL = std::max (blkOutPkL, std::abs (finalL));
            blkOutPkR = std::max (blkOutPkR, std::abs (finalR));
            // Lightweight 4x inter-sample True Peak estimate
            for (int k = 1; k <= 3; ++k)
            {
                const float frac = 0.25f * (float) k;
                const float il = prevOutL + (finalL - prevOutL) * frac;
                const float ir = prevOutR + (finalR - prevOutR) * frac;
                blkTruePk = std::max (blkTruePk, std::max (std::abs (il), std::abs (ir)));
            }
            blkTruePk = std::max (blkTruePk, std::max (std::abs (finalL), std::abs (finalR)));
            prevOutL = finalL; prevOutR = finalR;

            outRmsSqL += alphaMeter * ((double) finalL * finalL - outRmsSqL);
            outRmsSqR += alphaMeter * ((double) finalR * finalR - outRmsSqR);
            lufsOut.push (finalL, finalR);

            if (drawUi)
            {
                fftPost[(size_t) wp] = 0.5f * (finalL + finalR);
                wp = (wp + 1) & mb5::kRingMask;
                if (++histCounter >= histStep)
                {
                    histCounter = 0;
                    const int hp = (histWriteIdx.load (std::memory_order_relaxed) + 1) & (mb5::kHistSize - 1);
                    hist[0][(size_t) hp] = { inDetDb, inGr };
                    for (int b = 0; b < 5; ++b)
                        hist[b + 1][(size_t) hp] = { mb5::linToDb ((float) std::sqrt (std::max (0.0, bDetSq[b]))), bEnvDb[b] };
                    hist[6][(size_t) hp] = { outDetDb, outGr };
                    histWriteIdx.store (hp, std::memory_order_release);
                }
            }
        }

        if (drawUi) fftWritePos.store (wp, std::memory_order_release);

        // Publish meters
        inPkL.store (mb5::linToDb (blkInPkL));   inPkR.store (mb5::linToDb (blkInPkR));
        outPkL.store (mb5::linToDb (blkOutPkL)); outPkR.store (mb5::linToDb (blkOutPkR));
        outTruePeakDb.store (mb5::linToDb (blkTruePk));
        const float iRmsL = mb5::linToDb ((float) std::sqrt (std::max (0.0, inRmsSqL)));
        const float iRmsR = mb5::linToDb ((float) std::sqrt (std::max (0.0, inRmsSqR)));
        const float oRmsL = mb5::linToDb ((float) std::sqrt (std::max (0.0, outRmsSqL)));
        const float oRmsR = mb5::linToDb ((float) std::sqrt (std::max (0.0, outRmsSqR)));
        inRmsL.store (iRmsL); inRmsR.store (iRmsR);
        outRmsL.store (oRmsL); outRmsR.store (oRmsR);
        inGrDb.store (blkInGrMin); outGrDb.store (blkOutGrMin);
        inDetDbAtom.store (mb5::linToDb ((float) std::sqrt (std::max (0.0, inDetSq))));
        inDetPkAtom.store (mb5::linToDb (blkInDetPk));
        outDetDbAtom.store (mb5::linToDb ((float) std::sqrt (std::max (0.0, outDetSq))));
        outDetPkAtom.store (mb5::linToDb (blkOutDetPk));

        const float iLm = lufsIn.getM(), oLm = lufsOut.getM();
        inLufsM.store (iLm); inLufsS.store (lufsIn.getS()); inLufsI.store (lufsIn.getI());
        outLufsM.store (oLm); outLufsS.store (lufsOut.getS()); outLufsI.store (lufsOut.getI());
        const float iRmsAvg = 0.5f * (iRmsL + iRmsR), oRmsAvg = 0.5f * (oRmsL + oRmsR);
        deltaRmsDb.store ((iRmsAvg < -80.0f && oRmsAvg < -80.0f) ? 0.0f : (oRmsAvg - iRmsAvg));
        deltaLufsDb.store ((iLm < -68.0f && oLm < -68.0f) ? 0.0f : (oLm - iLm));

        for (int b = 0; b < 5; ++b)
        {
            bRmsLAtom[b].store (mb5::linToDb ((float) std::sqrt (std::max (0.0, bRmsSqL[b]))));
            bRmsRAtom[b].store (mb5::linToDb ((float) std::sqrt (std::max (0.0, bRmsSqR[b]))));
            bPkLAtom[b].store (mb5::linToDb (blkBPkL[b]));
            bPkRAtom[b].store (mb5::linToDb (blkBPkR[b]));
            bGrAtom[b].store (blkBGrMin[b]);
            bDetDbAtom[b].store (mb5::linToDb ((float) std::sqrt (std::max (0.0, bDetSq[b]))));
            bDetPkAtom[b].store (mb5::linToDb (blkBDetPk[b]));
        }
    }

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }
    const juce::String getName() const override { return "MB5"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    bool isMidiEffect() const override { return false; }
    double getTailLengthSeconds() const override { return 0.5; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram (int) override {}
    const juce::String getProgramName (int) override { return {}; }
    void changeProgramName (int, const juce::String&) override {}

    void getStateInformation (juce::MemoryBlock& dest) override
    {
        slots[activeSlot] = apvts.copyState();
        juce::ValueTree root ("MB5_ROOT");
        root.setProperty ("activeSlot", activeSlot, nullptr);
        root.setProperty ("presetName", currentPresetName, nullptr);
        for (int i = 0; i < 4; ++i)
        {
            auto s = slots[i].createCopy();
            juce::ValueTree wrap ("SLOT_" + juce::String (i));
            wrap.addChild (s, 0, nullptr);
            root.addChild (wrap, -1, nullptr);
        }
        if (auto xml = root.createXml()) copyXmlToBinary (*xml, dest);
    }

    void setStateInformation (const void* data, int size) override
    {
        if (auto xml = getXmlFromBinary (data, size))
        {
            auto root = juce::ValueTree::fromXml (*xml);
            if (root.hasType ("MB5_ROOT"))
            {
                activeSlot = juce::jlimit (0, 3, (int) root.getProperty ("activeSlot", 0));
                currentPresetName = root.getProperty ("presetName", "Default - Guitar Palm Mute").toString();
                for (int i = 0; i < 4; ++i)
                {
                    auto wrap = root.getChildWithName ("SLOT_" + juce::String (i));
                    if (wrap.isValid() && wrap.getNumChildren() > 0)
                        slots[i] = wrap.getChild (0).createCopy();
                }
                apvts.replaceState (slots[activeSlot].createCopy());
            }
            else if (root.hasType (apvts.state.getType()))
            {
                apvts.replaceState (root);
                slots[activeSlot] = root.createCopy();
            }
        }
    }

    // ---------- Helpers for UI: Slots / Presets / Reset / Linked Thresh ----------
    void switchSlot (int idx)
    {
        idx = juce::jlimit (0, 3, idx);
        if (idx == activeSlot) return;
        slots[activeSlot] = apvts.copyState();
        activeSlot = idx;
        apvts.replaceState (slots[activeSlot].createCopy());
    }

    void copyCurrentToSlot (int idx)
    {
        idx = juce::jlimit (0, 3, idx);
        slots[idx] = apvts.copyState();
    }

    int getActiveSlot() const { return activeSlot; }

    void resetAllParams()
    {
        undoManager.beginNewTransaction ("Reset");
        for (auto* p : getParameters())
            if (auto* rp = dynamic_cast<juce::RangedAudioParameter*> (p))
                rp->setValueNotifyingHost (rp->getDefaultValue());
    }

    void resetLufsIntegrated() { lufsIn.resetIntegrated(); lufsOut.resetIntegrated(); }

    void setParamNorm (const juce::String& id, float rawVal)
    {
        if (auto* p = apvts.getParameter (id))
            p->setValueNotifyingHost (p->convertTo0to1 (rawVal));
    }

    void applyBandThreshWithLink (int srcBand, float newVal)
    {
        const bool linked = pp.linkThresh->load() > 0.5f;
        const float oldVal = pp.bThresh[srcBand]->load();
        const float delta = newVal - oldVal;
        if (!linked || std::abs (delta) < 1.0e-4f)
        {
            setParamNorm (mb5::bandId (srcBand, "thresh"), mb5::clampf (newVal, -60.0f, 0.0f));
            return;
        }
        for (int b = 0; b < 5; ++b)
            setParamNorm (mb5::bandId (b, "thresh"), mb5::clampf (pp.bThresh[b]->load() + delta, -60.0f, 0.0f));
    }

    float getMeanBandThresh() const
    {
        float s = 0.0f;
        for (int b = 0; b < 5; ++b) s += pp.bThresh[b]->load();
        return s * 0.2f;
    }

    void shiftAllBandThreshToMean (float newMean)
    {
        const float delta = newMean - getMeanBandThresh();
        for (int b = 0; b < 5; ++b)
            setParamNorm (mb5::bandId (b, "thresh"), mb5::clampf (pp.bThresh[b]->load() + delta, -60.0f, 0.0f));
    }

    static juce::File getPresetFolder()
    {
        return juce::File::getSpecialLocation (juce::File::userApplicationDataDirectory)
            .getChildFile ("RMK Mykolaiv").getChildFile ("MB5").getChildFile ("Presets");
    }

    juce::StringArray getFactoryPresetNames() const
    {
        return { "Default - Guitar Palm Mute", "Neutral (1:1)", "Vocal Control", "Drum Bus Glue" };
    }

    juce::StringArray getUserPresetNames() const
    {
        juce::StringArray names;
        for (const auto& f : getPresetFolder().findChildFiles (juce::File::findFiles, false, "*.xml"))
            names.add (f.getFileNameWithoutExtension());
        names.sort (true);
        return names;
    }

    void loadFactoryPreset (int idx)
    {
        resetAllParams();
        if (idx == 0) { currentPresetName = "Default - Guitar Palm Mute"; }
        else if (idx == 1)
        {
            currentPresetName = "Neutral (1:1)";
            setParamNorm ("outLimitOn", 0.0f);
            for (int b = 0; b < 5; ++b) { setParamNorm (mb5::bandId (b, "thresh"), 0.0f); setParamNorm (mb5::bandId (b, "ratio"), 1.0f); }
        }
        else if (idx == 2)
        {
            currentPresetName = "Vocal Control";
            setParamNorm ("inOn", 1.0f); setParamNorm ("inAuto", 1.0f); setParamNorm ("inTarget", -18.0f);
            setParamNorm ("xover0", 120.0f); setParamNorm ("xover1", 400.0f);
            setParamNorm ("xover2", 2200.0f); setParamNorm ("xover3", 6500.0f);
            const float th[5] = { -22.0f, -18.0f, -16.0f, -19.0f, -17.0f };
            for (int b = 0; b < 5; ++b) { setParamNorm (mb5::bandId (b, "thresh"), th[b]); setParamNorm (mb5::bandId (b, "ratio"), 2.5f); }
        }
        else if (idx == 3)
        {
            currentPresetName = "Drum Bus Glue";
            setParamNorm ("xover0", 100.0f); setParamNorm ("xover1", 300.0f);
            setParamNorm ("xover2", 1800.0f); setParamNorm ("xover3", 5500.0f);
            setParamNorm ("rmsWin", 60.0f);
            for (int b = 0; b < 5; ++b) { setParamNorm (mb5::bandId (b, "thresh"), -14.0f); setParamNorm (mb5::bandId (b, "ratio"), 3.0f); setParamNorm (mb5::bandId (b, "atk"), 25.0f); setParamNorm (mb5::bandId (b, "rel"), 140.0f); }
        }
    }

    bool saveUserPreset (const juce::String& name)
    {
        const auto safe = juce::File::createLegalFileName (name.trim());
        if (safe.isEmpty()) return false;
        getPresetFolder().createDirectory();
        if (auto xml = apvts.copyState().createXml())
        {
            if (xml->writeTo (getPresetFolder().getChildFile (safe + ".xml")))
            {
                currentPresetName = safe;
                return true;
            }
        }
        return false;
    }

    bool loadUserPreset (const juce::String& name)
    {
        auto f = getPresetFolder().getChildFile (name + ".xml");
        if (!f.existsAsFile()) return false;
        if (auto xml = juce::XmlDocument::parse (f))
        {
            auto vt = juce::ValueTree::fromXml (*xml);
            if (vt.isValid() && vt.hasType (apvts.state.getType()))
            {
                apvts.replaceState (vt);
                currentPresetName = name;
                return true;
            }
        }
        return false;
    }

    bool deleteUserPreset (const juce::String& name)
    {
        auto f = getPresetFolder().getChildFile (name + ".xml");
        return f.existsAsFile() && f.deleteFile();
    }

    // ---------- Public state shared with Editor ----------
    juce::UndoManager undoManager;
    juce::AudioProcessorValueTreeState apvts;
    mb5::ParamPtrs pp;
    juce::String currentPresetName { "Default - Guitar Palm Mute" };

    std::atomic<bool>  uiActive { false };
    std::atomic<float> currentSrHz { 48000.0f };
    std::atomic<float> inPkL { -100.0f }, inPkR { -100.0f }, inRmsL { -100.0f }, inRmsR { -100.0f }, inGrDb { 0.0f };
    std::atomic<float> inLufsM { -70.0f }, inLufsS { -70.0f }, inLufsI { -70.0f };
    std::atomic<float> inDetDbAtom { -100.0f }, inDetPkAtom { -100.0f };
    std::atomic<float> outPkL { -100.0f }, outPkR { -100.0f }, outRmsL { -100.0f }, outRmsR { -100.0f }, outGrDb { 0.0f }, outTruePeakDb { -100.0f };
    std::atomic<float> outLufsM { -70.0f }, outLufsS { -70.0f }, outLufsI { -70.0f };
    std::atomic<float> outDetDbAtom { -100.0f }, outDetPkAtom { -100.0f };
    std::atomic<float> deltaRmsDb { 0.0f }, deltaLufsDb { 0.0f };
    std::atomic<float> bRmsLAtom[5], bRmsRAtom[5], bPkLAtom[5], bPkRAtom[5], bGrAtom[5], bDetDbAtom[5], bDetPkAtom[5];

    std::array<float, mb5::kRingSize> fftPre {}, fftPost {};
    std::atomic<int> fftWritePos { 0 };
    std::array<std::array<mb5::HistPoint, mb5::kHistSize>, 7> hist {};
    std::atomic<int> histWriteIdx { 0 };

private:
    void bindParamPtrs()
    {
        pp.bypass = apvts.getRawParameterValue ("bypass");
        pp.delta = apvts.getRawParameterValue ("delta");
        pp.deltaMode = apvts.getRawParameterValue ("deltaMode");
        pp.linkThresh = apvts.getRawParameterValue ("linkThresh");
        pp.tcr = apvts.getRawParameterValue ("tcr");
        pp.rmsWin = apvts.getRawParameterValue ("rmsWin");
        pp.inMeterMode = apvts.getRawParameterValue ("inMeterMode");
        pp.outMeterMode = apvts.getRawParameterValue ("outMeterMode");
        for (int k = 0; k < 4; ++k) pp.xover[k] = apvts.getRawParameterValue ("xover" + juce::String (k));
        pp.inOn = apvts.getRawParameterValue ("inOn");
        pp.inAuto = apvts.getRawParameterValue ("inAuto");
        pp.inThresh = apvts.getRawParameterValue ("inThresh");
        pp.inTarget = apvts.getRawParameterValue ("inTarget");
        pp.inRatio = apvts.getRawParameterValue ("inRatio");
        pp.inAtk = apvts.getRawParameterValue ("inAtk");
        pp.inRel = apvts.getRawParameterValue ("inRel");
        pp.inGain = apvts.getRawParameterValue ("inGain");
        pp.outCompOn = apvts.getRawParameterValue ("outCompOn");
        pp.outLimitOn = apvts.getRawParameterValue ("outLimitOn");
        pp.outMatch = apvts.getRawParameterValue ("outMatch");
        pp.outThresh = apvts.getRawParameterValue ("outThresh");
        pp.outRatio = apvts.getRawParameterValue ("outRatio");
        pp.outAtk = apvts.getRawParameterValue ("outAtk");
        pp.outRel = apvts.getRawParameterValue ("outRel");
        pp.outCeil = apvts.getRawParameterValue ("outCeil");
        pp.outGain = apvts.getRawParameterValue ("outGain");
        for (int b = 0; b < 5; ++b)
        {
            pp.bThresh[b] = apvts.getRawParameterValue (mb5::bandId (b, "thresh"));
            pp.bRatio[b]  = apvts.getRawParameterValue (mb5::bandId (b, "ratio"));
            pp.bKnee[b]   = apvts.getRawParameterValue (mb5::bandId (b, "knee"));
            pp.bType[b]   = apvts.getRawParameterValue (mb5::bandId (b, "type"));
            pp.bGain[b]   = apvts.getRawParameterValue (mb5::bandId (b, "gain"));
            pp.bAtk[b]    = apvts.getRawParameterValue (mb5::bandId (b, "atk"));
            pp.bRel[b]    = apvts.getRawParameterValue (mb5::bandId (b, "rel"));
            pp.bSolo[b]   = apvts.getRawParameterValue (mb5::bandId (b, "solo"));
            pp.bByp[b]    = apvts.getRawParameterValue (mb5::bandId (b, "byp"));
            bRmsLAtom[b].store (-100.0f); bRmsRAtom[b].store (-100.0f);
            bPkLAtom[b].store (-100.0f);  bPkRAtom[b].store (-100.0f);
            bGrAtom[b].store (0.0f);      bDetDbAtom[b].store (-100.0f); bDetPkAtom[b].store (-100.0f);
        }
    }

    void updateXoverCoeffs (bool force)
    {
        double f[4];
        f[0] = (double) pp.xover[0]->load();
        f[1] = std::max (f[0] + 20.0, (double) pp.xover[1]->load());
        f[2] = std::max (f[1] + 20.0, (double) pp.xover[2]->load());
        f[3] = std::max (f[2] + 20.0, (double) pp.xover[3]->load());
        for (int k = 0; k < 4; ++k) f[k] = std::min (sr * 0.44, std::max (20.0, f[k]));
        bool changed = force;
        for (int k = 0; k < 4; ++k) if (std::abs (f[k] - lastFc[k]) > 0.25) changed = true;
        if (changed)
        {
            for (int k = 0; k < 4; ++k) lastFc[k] = f[k];
            xoverL.setFreqs (sr, f);
            xoverR.setFreqs (sr, f);
        }
    }

    double sr = 48000.0;
    double lastFc[4] { -1.0, -1.0, -1.0, -1.0 };
    mb5::Xover5 xoverL, xoverR;
    mb5::LufsMeter lufsIn, lufsOut;
    double inRmsSqL = 0.0, inRmsSqR = 0.0, outRmsSqL = 0.0, outRmsSqR = 0.0;
    double inDetSq = 0.0, outDetSq = 0.0, matchInSq = 0.0, matchOutSq = 0.0;
    double bDetSq[5] {}, bRmsSqL[5] {}, bRmsSqR[5] {};
    float inCompEnvDb = 0.0f, outCompEnvDb = 0.0f, bEnvDb[5] {}, limEnv = 1.0f, matchGainDb = 0.0f;
    float prevOutL = 0.0f, prevOutR = 0.0f;
    int histCounter = 0, histStep = 960;
    juce::ValueTree slots[4];
    int activeSlot = 0;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (MB5Processor)
};

// === КОНЕЦ ЧАСТИ 1 (вставь Часть 2 прямо ниже этой строки) ===
// === НАЧАЛО ЧАСТИ 2 ===

namespace mb5ui
{
static const juce::Colour kBg        (0xff14181e);
static const juce::Colour kPanel     (0xff1e242c);
static const juce::Colour kBox       (0xff12161c);
static const juce::Colour kBorder    (0xff2e3744);
static const juce::Colour kText      (0xffdce4ee);
static const juce::Colour kMuted     (0xff7e8b9b);
static const juce::Colour kCyan      (0xff28c8e8);
static const juce::Colour kBlueBg    (0xff1b4d6b);
static const juce::Colour kBlueEdge  (0xff2fa8dc);
static const juce::Colour kAmber     (0xfff5a623);
static const juce::Colour kAmberBg   (0xff4a3312);
static const juce::Colour kRed       (0xffd94436);
static const juce::Colour kRedMuted  (0xff8f3b36);

inline juce::Font uiFont (float sz, bool bold = false)
{
    return juce::Font (sz, bold ? juce::Font::bold : juce::Font::plain);
}

inline juce::Font monoFont (float sz, bool bold = false)
{
    return juce::Font (juce::Font::getDefaultMonospacedFontName(), sz,
                       bold ? juce::Font::bold : juce::Font::plain);
}

inline juce::String fmtDb (float v, bool sign = false)
{
    if (v <= -90.0f) return "-Inf";
    return (sign && v > 0.05f ? "+" : "") + juce::String (v, 1) + " dB";
}

inline juce::String fmtFreq (float hz)
{
    if (hz >= 1000.0f) return juce::String (hz, 0) + " Hz";
    return juce::String ((int) std::round (hz)) + " Hz";
}

inline bool parseNumberText (const juce::String& raw, float& outVal)
{
    auto s = raw.trim().toLowerCase().replaceCharacter (',', '.');
    bool kilo = false;
    s = s.replace ("dbfs", "").replace ("lufs", "").replace ("db", "")
         .replace ("hz", "").replace ("ms", "").replace (":1", "").replace ("%", "").trim();
    if (s.endsWithChar ('k')) { kilo = true; s = s.dropLastCharacters (1).trim(); }
    if (s.isEmpty() || s == "+" || s == "-") return false;
    char* end = nullptr;
    const double d = std::strtod (s.toRawUTF8(), &end);
    if (end == s.toRawUTF8()) return false;
    outVal = (float) (kilo ? d * 1000.0 : d);
    return std::isfinite (outVal);
}

// ---------- Flat toggle / action pill button ----------
class FlatBtn : public juce::Component
{
public:
    FlatBtn (const juce::String& label, juce::Colour onBg, juce::Colour onEdge, juce::Colour onTxt)
        : text (label), activeBg (onBg), activeEdge (onEdge), activeTxt (onTxt) {}

    void setText (const juce::String& t) { if (text != t) { text = t; repaint(); } }
    void setActive (bool a) { if (active != a) { active = a; repaint(); } }
    bool isActive() const { return active; }
    void setFontSize (float sz, bool bold = false) { fontSize = sz; isBold = bold; repaint(); }

    std::function<void()> onClick;
    std::function<void()> onRightClick;

    void paint (juce::Graphics& g) override
    {
        auto r = getLocalBounds().toFloat().reduced (0.5f);
        auto bg = active ? activeBg : (hovered ? juce::Colour (0xff2a323e) : juce::Colour (0xff1a2028));
        auto bd = active ? activeEdge : (hovered ? juce::Colour (0xff485568) : kBorder);
        auto tx = active ? activeTxt : kText.withAlpha (0.85f);
        g.setColour (bg);
        g.fillRoundedRectangle (r, 3.0f);
        g.setColour (bd);
        g.drawRoundedRectangle (r, 3.0f, active ? 1.2f : 1.0f);
        g.setColour (tx);
        g.setFont (uiFont (fontSize, isBold || active));
        g.drawText (text, getLocalBounds(), juce::Justification::centred, false);
    }

    void mouseEnter (const juce::MouseEvent&) override { hovered = true; repaint(); }
    void mouseExit  (const juce::MouseEvent&) override { hovered = false; repaint(); }
    void mouseDown  (const juce::MouseEvent& e) override
    {
        if (e.mods.isPopupMenu()) { if (onRightClick) onRightClick(); }
        else if (onClick) onClick();
    }

private:
    juce::String text;
    juce::Colour activeBg, activeEdge, activeTxt;
    bool active = false, hovered = false, isBold = false;
    float fontSize = 11.0f;
};

// ---------- Numeric box: LMB drag, Shift fine, DblClick default, RMB type ----------
class NumBox : public juce::Component
{
public:
    NumBox (float lo, float hi, float def, float step, std::function<juce::String (float)> fmt)
        : minV (lo), maxV (hi), defV (def), stepV (step), formatter (std::move (fmt))
    {
        setMouseCursor (juce::MouseCursor::UpDownResizeCursor);
        setWantsKeyboardFocus (true);
    }

    std::function<float()> getValue;
    std::function<void (float)> setValue;
    std::function<void()> beginGesture, endGesture;
    bool showSteppers = true;
    bool amberAccent = false;

    void bindParam (juce::AudioProcessorValueTreeState& apvts, const juce::String& id)
    {
        auto* p = apvts.getParameter (id);
        auto* rp = apvts.getRawParameterValue (id);
        if (p == nullptr || rp == nullptr) return;
        const auto rng = p->getNormalisableRange();
        minV = rng.start; maxV = rng.end;
        defV = p->convertFrom0to1 (p->getDefaultValue());
        stepV = rng.interval > 0.0f ? rng.interval : (maxV - minV) * 0.01f;
        getValue = [rp]() { return rp->load(); };
        setValue = [p] (float v) { p->setValueNotifyingHost (p->convertTo0to1 (v)); };
        beginGesture = [p]() { p->beginChangeGesture(); };
        endGesture = [p]() { p->endChangeGesture(); };
    }

    void paint (juce::Graphics& g) override
    {
        auto r = getLocalBounds().toFloat().reduced (0.5f);
        g.setColour (kBox);
        g.fillRoundedRectangle (r, 3.0f);
        g.setColour (amberAccent ? kAmber.withAlpha (0.7f) : (hovered ? juce::Colour (0xff485568) : kBorder));
        g.drawRoundedRectangle (r, 3.0f, 1.0f);

        const float val = getValue ? getValue() : defV;
        auto textRect = getLocalBounds().reduced (4, 0);
        if (showSteppers && getWidth() >= 54)
        {
            textRect.removeFromRight (11);
            const float ax = (float) getWidth() - 9.0f;
            const float cy = getHeight() * 0.5f;
            g.setColour (kMuted.withAlpha (0.75f));
            juce::Path up, dn;
            up.addTriangle (ax - 3.0f, cy - 2.0f, ax + 3.0f, cy - 2.0f, ax, cy - 6.0f);
            dn.addTriangle (ax - 3.0f, cy + 2.0f, ax + 3.0f, cy + 2.0f, ax, cy + 6.0f);
            g.fillPath (up);
            g.fillPath (dn);
        }

        g.setColour (kText);
        g.setFont (monoFont (11.0f));
        g.drawText (formatter ? formatter (val) : juce::String (val, 1),
                    textRect, juce::Justification::centred, false);
    }

    void mouseEnter (const juce::MouseEvent&) override { hovered = true; repaint(); }
    void mouseExit  (const juce::MouseEvent&) override { hovered = false; repaint(); }

    void mouseDown (const juce::MouseEvent& e) override
    {
        if (e.mods.isPopupMenu()) { openEditor(); return; }
        if (showSteppers && getWidth() >= 54 && e.x >= getWidth() - 13)
        {
            const float delta = (e.y < getHeight() / 2) ? stepV : -stepV;
            const float mult = e.mods.isShiftDown() ? 0.25f : (stepV < 1.0f ? 1.0f : 1.0f);
            if (beginGesture) beginGesture();
            if (setValue && getValue) setValue (mb5::clampf (getValue() + delta * mult, minV, maxV));
            if (endGesture) endGesture();
            repaint();
            return;
        }
        dragStartVal = getValue ? getValue() : defV;
        dragStartY = e.y;
        dragging = true;
        if (beginGesture) beginGesture();
    }

    void mouseDrag (const juce::MouseEvent& e) override
    {
        if (!dragging || !setValue) return;
        const float range = maxV - minV;
        const float sens = e.mods.isShiftDown() ? 0.0012f : 0.0065f;
        const float nv = mb5::clampf (dragStartVal + (float) (dragStartY - e.y) * range * sens, minV, maxV);
        setValue (nv);
        repaint();
    }

    void mouseUp (const juce::MouseEvent&) override
    {
        if (dragging) { dragging = false; if (endGesture) endGesture(); }
    }

    void mouseDoubleClick (const juce::MouseEvent& e) override
    {
        if (e.mods.isPopupMenu() || !setValue) return;
        if (beginGesture) beginGesture();
        setValue (defV);
        if (endGesture) endGesture();
        repaint();
    }

    void mouseWheelMove (const juce::MouseEvent& e, const juce::MouseWheelDetails& w) override
    {
        if (!setValue || !getValue || std::abs (w.deltaY) < 1.0e-4f) return;
        const float dir = w.deltaY > 0.0f ? 1.0f : -1.0f;
        const float st = e.mods.isShiftDown() ? stepV : std::max (stepV, (maxV - minV) * 0.02f);
        if (beginGesture) beginGesture();
        setValue (mb5::clampf (getValue() + dir * st, minV, maxV));
        if (endGesture) endGesture();
        repaint();
    }

    void resized() override { if (editor) editor->setBounds (getLocalBounds()); }

private:
    void openEditor()
    {
        editor = std::make_unique<juce::TextEditor>();
        editor->setBounds (getLocalBounds());
        editor->setFont (monoFont (11.0f));
        editor->setColour (juce::TextEditor::backgroundColourId, juce::Colour (0xff0c1015));
        editor->setColour (juce::TextEditor::textColourId, juce::Colours::white);
        editor->setColour (juce::TextEditor::outlineColourId, kCyan);
        editor->setColour (juce::TextEditor::focusedOutlineColourId, kCyan);
        editor->setJustification (juce::Justification::centred);
        editor->setText (juce::String (getValue ? getValue() : defV, stepV < 1.0f ? 1 : 0), false);
        editor->onReturnKey = [this]() { commitEditor(); };
        editor->onEscapeKey = [this]() { closeEditor(); };
        editor->onFocusLost = [this]() { closeEditor(); };
        addAndMakeVisible (*editor);
        editor->grabKeyboardFocus();
        editor->selectAll();
    }

    void commitEditor()
    {
        if (!editor) return;
        float parsed = 0.0f;
        if (parseNumberText (editor->getText(), parsed) && setValue)
        {
            if (beginGesture) beginGesture();
            setValue (mb5::clampf (parsed, minV, maxV));
            if (endGesture) endGesture();
        }
        closeEditor();
    }

    void closeEditor()
    {
        juce::MessageManager::callAsync ([sp = juce::Component::SafePointer<NumBox> (this)]()
        {
            if (sp != nullptr) { sp->editor.reset(); sp->repaint(); }
        });
    }

    float minV = 0.0f, maxV = 1.0f, defV = 0.0f, stepV = 0.1f;
    float dragStartVal = 0.0f;
    int dragStartY = 0;
    bool hovered = false, dragging = false;
    std::function<juce::String (float)> formatter;
    std::unique_ptr<juce::TextEditor> editor;
};

// ---------- Flat horizontal slider ----------
class FlatSlider : public juce::Component
{
public:
    FlatSlider (juce::Colour accentCol = kCyan) : accent (accentCol) { setMouseCursor (juce::MouseCursor::PointingHandCursor); }
    std::function<float()> getNorm;
    std::function<void (float)> setNorm;
    std::function<void()> beginGesture, endGesture;

    void bindParam (juce::AudioProcessorValueTreeState& apvts, const juce::String& id)
    {
        auto* p = apvts.getParameter (id);
        if (!p) return;
        getNorm = [p]() { return p->getValue(); };
        setNorm = [p] (float n) { p->setValueNotifyingHost (mb5::clampf (n, 0.0f, 1.0f)); };
        beginGesture = [p]() { p->beginChangeGesture(); };
        endGesture = [p]() { p->endChangeGesture(); };
    }

    void paint (juce::Graphics& g) override
    {
        const float n = mb5::clampf (getNorm ? getNorm() : 0.0f, 0.0f, 1.0f);
        const float cy = getHeight() * 0.5f;
        const float x0 = 6.0f, x1 = (float) getWidth() - 6.0f;
        const float tx = x0 + n * (x1 - x0);
        g.setColour (kBox);
        g.fillRoundedRectangle (x0, cy - 2.0f, x1 - x0, 4.0f, 2.0f);
        g.setColour (accent.withAlpha (0.85f));
        g.fillRoundedRectangle (x0, cy - 2.0f, std::max (0.0f, tx - x0), 4.0f, 2.0f);
        g.setColour (accent == kAmber ? kAmber : juce::Colour (0xffc5d1df));
        g.fillEllipse (tx - 5.5f, cy - 5.5f, 11.0f, 11.0f);
        g.setColour (kBg);
        g.drawEllipse (tx - 5.5f, cy - 5.5f, 11.0f, 11.0f, 1.0f);
    }

    void mouseDown (const juce::MouseEvent& e) override { if (beginGesture) beginGesture(); updateFromX (e.x); }
    void mouseDrag (const juce::MouseEvent& e) override { updateFromX (e.x); }
    void mouseUp   (const juce::MouseEvent&)   override { if (endGesture) endGesture(); }

private:
    void updateFromX (int x)
    {
        if (!setNorm) return;
        const float x0 = 6.0f, x1 = (float) getWidth() - 6.0f;
        setNorm (mb5::clampf (((float) x - x0) / std::max (1.0f, x1 - x0), 0.0f, 1.0f));
        repaint();
    }
    juce::Colour accent;
};

// ---------- Stereo RMS/Peak Meter + Amber Threshold Handle + GR Bar ----------
class MeterView : public juce::Component
{
public:
    bool bipolarGr = false;
    bool showLRLabel = true;
    bool dimThresh = false;
    float rmsL = -100.0f, rmsR = -100.0f, pkL = -100.0f, pkR = -100.0f, grDb = 0.0f, thrDb = -18.0f;
    std::function<void (float)> onThrDrag;
    std::function<void()> onThrBegin, onThrEnd;

    void paint (juce::Graphics& g) override
    {
        const int w = getWidth(), h = getHeight();
        const int topPad = 6, botPad = showLRLabel ? 16 : 6;
        const float mY = (float) topPad;
        const float mH = (float) std::max (20, h - topPad - botPad);

        auto dbToY = [mY, mH] (float db) { return mY + (1.0f - mb5::clampf ((db + 60.0f) / 60.0f, 0.0f, 1.0f)) * mH; };

        // Scale ticks
        g.setFont (monoFont (8.5f));
        const int ticks[] = { 0, -6, -12, -18, -24, -30, -42, -48, -54, -60 };
        for (int t : ticks)
        {
            const float ty = dbToY ((float) t);
            g.setColour (kMuted.withAlpha (0.8f));
            g.drawText (juce::String (t), 0, (int) ty - 5, 22, 10, juce::Justification::right, false);
            g.setColour (kBorder.withAlpha (0.65f));
            g.drawHorizontalLine ((int) ty, 24.0f, 27.0f);
        }

        const float bx0 = 30.0f;
        const float barW = std::max (6.0f, ((float) w - 58.0f) * 0.5f - 2.0f);
        const float bxL = bx0, bxR = bx0 + barW + 4.0f;
        const float grX = bxR + barW + 7.0f;
        const float grW = std::max (7.0f, (float) w - grX - 2.0f);

        auto drawBar = [&] (float x, float rms, float pk)
        {
            g.setColour (kBox);
            g.fillRect (x, mY, barW, mH);
            const float ry = dbToY (rms);
            const float bh = mY + mH - ry;
            if (bh > 0.5f)
            {
                juce::ColourGradient grad (kCyan, x, ry, juce::Colour (0xff127fa8), x, mY + mH, false);
                g.setGradientFill (grad);
                g.fillRect (x + 1.0f, ry, barW - 2.0f, bh);
            }
            if (pk > -60.0f)
            {
                const float py = dbToY (pk);
                g.setColour (pk > 0.0f ? kRed : juce::Colour (0xffa8f5ff));
                g.fillRect (x + 1.0f, py - 1.0f, barW - 2.0f, 2.0f);
            }
        };
        drawBar (bxL, rmsL, pkL);
        drawBar (bxR, rmsR, pkR);

        // GR bar
        g.setColour (kBox);
        g.fillRect (grX, mY, grW, mH);
        if (bipolarGr)
        {
            const float mid = mY + mH * 0.5f;
            const float norm = mb5::clampf (grDb / 12.0f, -1.0f, 1.0f);
            const float gh = std::abs (norm) * (mH * 0.5f);
            g.setColour (norm >= 0.0f ? kCyan : kAmber);
            g.fillRect (grX + 1.0f, norm >= 0.0f ? mid - gh : mid, grW - 2.0f, gh);
            g.setColour (kMuted.withAlpha (0.6f));
            g.drawHorizontalLine ((int) mid, grX, grX + grW);
        }
        else
        {
            const float gh = mb5::clampf (-grDb / 18.0f, 0.0f, 1.0f) * mH;
            if (gh > 0.5f)
            {
                g.setColour (kAmber);
                g.fillRect (grX + 1.0f, mY, grW - 2.0f, gh);
            }
        }

        // Amber threshold line + left-pointing triangle
        const float ty = dbToY (thrDb);
        const auto tc = kAmber.withAlpha (dimThresh ? 0.45f : 1.0f);
        g.setColour (tc);
        g.fillRect (bxL - 1.0f, ty - 1.0f, (bxR + barW) - bxL + 3.0f, 2.0f);
        juce::Path tri;
        const float triX = bxR + barW + 2.0f;
        tri.addTriangle (triX, ty, triX + 5.5f, ty - 4.5f, triX + 5.5f, ty + 4.5f);
        g.fillPath (tri);

        if (showLRLabel)
        {
            g.setColour (kMuted);
            g.setFont (monoFont (9.0f));
            g.drawText ("L", (int) bxL, (int) (mY + mH + 2), (int) barW, 12, juce::Justification::centred, false);
            g.drawText ("R", (int) bxR, (int) (mY + mH + 2), (int) barW, 12, juce::Justification::centred, false);
            g.drawText ("GR", (int) grX - 3, (int) (mY + mH + 2), (int) grW + 6, 12, juce::Justification::centred, false);
        }
    }

    void mouseDown (const juce::MouseEvent& e) override
    {
        if (!onThrDrag) return;
        dragging = true;
        if (onThrBegin) onThrBegin();
        updateThr (e.y);
    }
    void mouseDrag (const juce::MouseEvent& e) override { if (dragging) updateThr (e.y); }
    void mouseUp   (const juce::MouseEvent&)   override { if (dragging) { dragging = false; if (onThrEnd) onThrEnd(); } }

private:
    void updateThr (int y)
    {
        const float mY = 6.0f, mH = (float) std::max (20, getHeight() - 6 - (showLRLabel ? 16 : 6));
        const float norm = mb5::clampf (1.0f - ((float) y - mY) / mH, 0.0f, 1.0f);
        onThrDrag (-60.0f + norm * 60.0f);
    }
    bool dragging = false;
};

// ---------- Crossover + Live Dual FFT Spectrum ----------
class CrossoverView : public juce::Component
{
public:
    CrossoverView (MB5Processor& p) : proc (p) {}

    bool showIn = true, showOut = true;
    int selectedBand = 1;
    std::array<float, mb5::kFftSize / 2> preDb {}, postDb {};

    void updateSpectrum()
    {
        if (!showIn && !showOut) return;
        const int wp = proc.fftWritePos.load (std::memory_order_acquire);
        auto run = [&] (const std::array<float, mb5::kRingSize>& ring, std::array<float, mb5::kFftSize / 2>& dst)
        {
            for (int i = 0; i < mb5::kFftSize; ++i)
                buf[(size_t) i] = ring[(size_t) ((wp - mb5::kFftSize + i) & mb5::kRingMask)];
            std::fill (buf.begin() + mb5::kFftSize, buf.end(), 0.0f);
            window.multiplyWithWindowingTable (buf.data(), mb5::kFftSize);
            fft.performFrequencyOnlyForwardTransform (buf.data());
            const float norm = 2.0f / (float) mb5::kFftSize;
            for (int k = 1; k < mb5::kFftSize / 2; ++k)
            {
                const float db = mb5::linToDb (buf[(size_t) k] * norm);
                dst[(size_t) k] = db > dst[(size_t) k] ? (0.45f * dst[(size_t) k] + 0.55f * db)
                                                        : (0.80f * dst[(size_t) k] + 0.20f * db);
            }
        };
        if (showIn)  run (proc.fftPre, preDb);
        if (showOut) run (proc.fftPost, postDb);
    }

    void paint (juce::Graphics& g) override
    {
        auto area = getLocalBounds().toFloat().reduced (28.0f, 8.0f);
        area.removeFromBottom (14.0f);
        g.setColour (kBox);
        g.fillRect (area);
        g.setColour (kBorder);
        g.drawRect (area, 1.0f);

        auto fToX = [area] (double f) {
            const double t = std::log (std::max (20.0, f) / 20.0) / std::log (20000.0 / 20.0);
            return area.getX() + (float) mb5::clampf ((float) t, 0.0f, 1.0f) * area.getWidth();
        };
        auto dbToY = [area] (float db) {
            return area.getBottom() - mb5::clampf ((db + 18.0f) / 36.0f, 0.0f, 1.0f) * area.getHeight();
        };
        auto specToY = [area] (float db) {
            return area.getBottom() - mb5::clampf ((db + 72.0f) / 72.0f, 0.0f, 1.0f) * area.getHeight();
        };

        // Grid
        g.setFont (monoFont (9.0f));
        const int dbLines[] = { 18, 12, 6, 0, -6, -12, -18 };
        for (int d : dbLines)
        {
            const float y = dbToY ((float) d);
            g.setColour (d == 0 ? kMuted.withAlpha (0.4f) : kBorder.withAlpha (0.5f));
            g.drawHorizontalLine ((int) y, area.getX(), area.getRight());
            g.setColour (kMuted);
            g.drawText ((d > 0 ? "+" : "") + juce::String (d), 2, (int) y - 6, 24, 12, juce::Justification::right, false);
        }
        const double fTicks[] = { 20, 63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000 };
        const char*  fNames[] = { "20", "63", "125", "250", "500", "1k", "2k", "4k", "8k", "16k" };
        for (int i = 0; i < 10; ++i)
        {
            const float x = fToX (fTicks[i]);
            g.setColour (kBorder.withAlpha (0.5f));
            g.drawVerticalLine ((int) x, area.getY(), area.getBottom());
            g.setColour (kMuted);
            g.drawText (fNames[i], (int) x - 14, (int) area.getBottom() + 2, 28, 12, juce::Justification::centred, false);
        }

        // Clip FFT + LR4 curves inside area
        g.saveState();
        g.reduceClipRegion (area.toNearestInt());

        const double sr = std::max (8000.0, (double) proc.currentSrHz.load());
        auto drawSpec = [&] (const std::array<float, mb5::kFftSize / 2>& data, juce::Colour stroke, bool fill)
        {
            juce::Path path;
            bool started = false;
            for (int px = 0; px <= (int) area.getWidth(); px += 2)
            {
                const double f = 20.0 * std::pow (1000.0, (double) px / std::max (1.0, (double) area.getWidth()));
                const int bin = juce::jlimit (1, mb5::kFftSize / 2 - 1, (int) std::round (f * mb5::kFftSize / sr));
                const float y = specToY (data[(size_t) bin]);
                const float x = area.getX() + (float) px;
                if (!started) { path.startNewSubPath (x, y); started = true; }
                else path.lineTo (x, y);
            }
            if (fill && started)
            {
                juce::Path fpath (path);
                fpath.lineTo (area.getRight(), area.getBottom());
                fpath.lineTo (area.getX(), area.getBottom());
                fpath.closeSubPath();
                g.setColour (stroke.withAlpha (0.20f));
                g.fillPath (fpath);
            }
            g.setColour (stroke);
            g.strokePath (path, juce::PathStrokeType (1.3f));
        };
        if (showIn)  drawSpec (preDb,  juce::Colour (0xff239cc7), true);
        if (showOut) drawSpec (postDb, juce::Colour (0xff70e8ff), false);

        // LR4 crossover magnitude curves
        double fc[4];
        for (int k = 0; k < 4; ++k) fc[k] = (double) proc.pp.xover[k]->load();
        for (int b = 0; b < 5; ++b)
        {
            juce::Path curve;
            for (int px = 0; px <= (int) area.getWidth(); px += 3)
            {
                const double f = 20.0 * std::pow (1000.0, (double) px / std::max (1.0, (double) area.getWidth()));
                const float db = mb5::linToDb ((float) mb5::bandMagLR4 (b, f, fc));
                const float y = dbToY (mb5::clampf (db, -22.0f, 18.0f));
                const float x = area.getX() + (float) px;
                if (px == 0) curve.startNewSubPath (x, y);
                else curve.lineTo (x, y);
            }
            g.setColour (b == selectedBand ? kCyan.withAlpha (0.85f) : kText.withAlpha (0.35f));
            g.strokePath (curve, juce::PathStrokeType (b == selectedBand ? 1.6f : 1.0f));
        }

        // Draggable crossover dividers
        for (int k = 0; k < 4; ++k)
        {
            const float x = fToX (fc[k]);
            g.setColour (dragIdx == k ? kAmber : kText.withAlpha (0.65f));
            g.drawVerticalLine ((int) x, area.getY(), area.getBottom());
            juce::Path handle;
            handle.addTriangle (x, area.getBottom() - 12.0f, x - 5.0f, area.getBottom() - 5.0f, x + 5.0f, area.getBottom() - 5.0f);
            g.fillPath (handle);
            g.fillRect (x - 5.0f, area.getBottom() - 5.0f, 10.0f, 5.0f);
        }
        g.restoreState();
    }

    void mouseDown (const juce::MouseEvent& e) override
    {
        auto area = getLocalBounds().toFloat().reduced (28.0f, 8.0f);
        area.removeFromBottom (14.0f);
        dragIdx = -1;
        float best = 10.0f;
        for (int k = 0; k < 4; ++k)
        {
            const double t = std::log (std::max (20.0, (double) proc.pp.xover[k]->load()) / 20.0) / std::log (1000.0);
            const float x = area.getX() + (float) t * area.getWidth();
            if (std::abs ((float) e.x - x) < best) { best = std::abs ((float) e.x - x); dragIdx = k; }
        }
        if (dragIdx >= 0)
            if (auto* p = proc.apvts.getParameter ("xover" + juce::String (dragIdx))) p->beginChangeGesture();
    }

    void mouseDrag (const juce::MouseEvent& e) override
    {
        if (dragIdx < 0) return;
        auto area = getLocalBounds().toFloat().reduced (28.0f, 8.0f);
        area.removeFromBottom (14.0f);
        const double t = mb5::clampf (((float) e.x - area.getX()) / std::max (1.0f, area.getWidth()), 0.0f, 1.0f);
        float f = (float) (20.0 * std::pow (1000.0, t));
        const float minGap = 1.20f;
        const float loBound = (dragIdx == 0) ? 30.0f : (proc.pp.xover[dragIdx - 1]->load() * minGap);
        const float hiBound = (dragIdx == 3) ? 14000.0f : (proc.pp.xover[dragIdx + 1]->load() / minGap);
        f = mb5::clampf (f, loBound, std::max (loBound, hiBound));
        proc.setParamNorm ("xover" + juce::String (dragIdx), f);
        repaint();
    }

    void mouseUp (const juce::MouseEvent&) override
    {
        if (dragIdx >= 0)
        {
            if (auto* p = proc.apvts.getParameter ("xover" + juce::String (dragIdx))) p->endChangeGesture();
            dragIdx = -1;
            repaint();
        }
    }

private:
    MB5Processor& proc;
    juce::dsp::FFT fft { mb5::kFftOrder };
    juce::dsp::WindowingFunction<float> window { mb5::kFftSize, juce::dsp::WindowingFunction<float>::hann };
    std::array<float, mb5::kFftSize * 2> buf {};
    int dragIdx = -1;
};

// ---------- Transfer Curve / Histogram / Scrolling GR History ----------
class TransferView : public juce::Component
{
public:
    TransferView (MB5Processor& p) : proc (p) { levelHist.fill (0.0f); trail.fill ({ -60.0f, -60.0f }); }

    int source = 2; // 0=IN, 1..5=BAND 1..5, 6=OUT
    int mode   = 0; // 0=CURVE, 1=HIST, 2=HISTORY

    void pushTelemetry()
    {
        const float det = getCurDetDb();
        const int bin = juce::jlimit (0, 59, (int) std::floor (det + 60.0f));
        for (float& h : levelHist) h *= 0.985f;
        if (det > -59.5f) levelHist[(size_t) bin] = std::min (1.0f, levelHist[(size_t) bin] + 0.14f);
        trail[(size_t) trailIdx] = { det, evalCurve (source, det) };
        trailIdx = (trailIdx + 1) % (int) trail.size();
    }

    void paint (juce::Graphics& g) override
    {
        auto area = getLocalBounds().toFloat().reduced (26.0f, 8.0f);
        area.removeFromBottom (12.0f);
        g.setColour (kBox);
        g.fillRect (area);
        g.setColour (kBorder);
        g.drawRect (area, 1.0f);

        auto dbToX = [area] (float d) { return area.getX() + mb5::clampf ((d + 60.0f) / 60.0f, 0.0f, 1.0f) * area.getWidth(); };
        auto dbToY = [area] (float d) { return area.getBottom() - mb5::clampf ((d + 60.0f) / 60.0f, 0.0f, 1.0f) * area.getHeight(); };

        if (mode == 2) // HISTORY scrolling ribbon
        {
            g.setFont (monoFont (8.5f));
            for (int d = 0; d >= -60; d -= 15)
            {
                const float y = dbToY ((float) d);
                g.setColour (kBorder.withAlpha (0.5f));
                g.drawHorizontalLine ((int) y, area.getX(), area.getRight());
                g.setColour (kMuted);
                g.drawText (juce::String (d), 0, (int) y - 5, 22, 10, juce::Justification::right, false);
            }
            const int head = proc.histWriteIdx.load (std::memory_order_acquire);
            juce::Path inPath, grFill;
            grFill.startNewSubPath (area.getX(), area.getY());
            for (int i = 0; i < mb5::kHistSize; ++i)
            {
                const int idx = (head + 1 + i) & (mb5::kHistSize - 1);
                const auto pt = proc.hist[(size_t) source][(size_t) idx];
                const float x = area.getX() + ((float) i / (float) (mb5::kHistSize - 1)) * area.getWidth();
                const float iy = dbToY (pt.inDb);
                if (i == 0) inPath.startNewSubPath (x, iy); else inPath.lineTo (x, iy);
                const float gy = area.getY() + mb5::clampf (-pt.grDb / 24.0f, 0.0f, 1.0f) * area.getHeight();
                grFill.lineTo (x, gy);
            }
            grFill.lineTo (area.getRight(), area.getY());
            grFill.closeSubPath();
            g.setColour (kAmber.withAlpha (0.28f));
            g.fillPath (grFill);
            g.setColour (kCyan);
            g.strokePath (inPath, juce::PathStrokeType (1.4f));
            g.setColour (kMuted);
            g.drawText ("IN (cyan)  /  GR (amber)", area.toNearestInt().reduced (6), juce::Justification::bottomLeft, false);
            return;
        }

        // CURVE / HIST grid
        g.setFont (monoFont (8.5f));
        for (int d = -60; d <= 0; d += 10)
        {
            const float x = dbToX ((float) d), y = dbToY ((float) d);
            g.setColour (kBorder.withAlpha (0.45f));
            g.drawVerticalLine ((int) x, area.getY(), area.getBottom());
            g.drawHorizontalLine ((int) y, area.getX(), area.getRight());
            g.setColour (kMuted);
            g.drawText (juce::String (d), 0, (int) y - 5, 22, 10, juce::Justification::right, false);
            g.drawText (juce::String (d), (int) x - 12, (int) area.getBottom() + 1, 24, 10, juce::Justification::centred, false);
        }

        if (mode == 1) // HIST bars behind curve
        {
            const float bw = area.getWidth() / 60.0f;
            for (int b = 0; b < 60; ++b)
            {
                const float bh = levelHist[(size_t) b] * area.getHeight() * 0.65f;
                if (bh > 1.0f)
                {
                    g.setColour (kCyan.withAlpha (0.22f));
                    g.fillRect (area.getX() + b * bw, area.getBottom() - bh, std::max (1.0f, bw - 1.0f), bh);
                }
            }
        }

        // Faint curves of other 4 bands
        if (source >= 1 && source <= 5)
        {
            for (int b = 1; b <= 5; ++b)
            {
                if (b == source) continue;
                juce::Path p;
                for (int d = -60; d <= 0; d += 2)
                {
                    const float x = dbToX ((float) d), y = dbToY (evalCurve (b, (float) d));
                    if (d == -60) p.startNewSubPath (x, y); else p.lineTo (x, y);
                }
                g.setColour (kText.withAlpha (0.18f));
                g.strokePath (p, juce::PathStrokeType (1.0f));
            }
        }

        // Active transfer curve
        juce::Path mainCurve;
        for (int d = -60; d <= 0; ++d)
        {
            const float x = dbToX ((float) d), y = dbToY (evalCurve (source, (float) d));
            if (d == -60) mainCurve.startNewSubPath (x, y); else mainCurve.lineTo (x, y);
        }
        g.setColour (kText);
        g.strokePath (mainCurve, juce::PathStrokeType (1.8f));

        // Trail + live cyan dot + hollow peak marker
        for (int i = 0; i < (int) trail.size(); ++i)
        {
            const int idx = (trailIdx + i) % (int) trail.size();
            const auto pt = trail[(size_t) idx];
            if (pt.first < -59.5f) continue;
            const float alpha = 0.04f + 0.35f * ((float) i / (float) trail.size());
            g.setColour (kCyan.withAlpha (alpha));
            g.fillEllipse (dbToX (pt.first) - 2.5f, dbToY (pt.second) - 2.5f, 5.0f, 5.0f);
        }
        const float curIn = getCurDetDb();
        const float curPk = getCurPkDb();
        if (curIn > -59.5f)
        {
            const float cx = dbToX (curIn), cy = dbToY (evalCurve (source, curIn));
            g.setColour (kCyan.withAlpha (0.30f));
            g.fillEllipse (cx - 10.0f, cy - 10.0f, 20.0f, 20.0f);
            g.setColour (kCyan);
            g.fillEllipse (cx - 5.0f, cy - 5.0f, 10.0f, 10.0f);
        }
        if (curPk > -59.5f)
        {
            const float px = dbToX (curPk), py = dbToY (evalCurve (source, curPk));
            g.setColour (juce::Colours::white.withAlpha (0.85f));
            g.drawEllipse (px - 3.5f, py - 3.5f, 7.0f, 7.0f, 1.2f);
        }
    }

private:
    float getCurDetDb() const
    {
        if (source == 0) return proc.inDetDbAtom.load();
        if (source == 6) return proc.outDetDbAtom.load();
        return proc.bDetDbAtom[source - 1].load();
    }
    float getCurPkDb() const
    {
        if (source == 0) return proc.inDetPkAtom.load();
        if (source == 6) return proc.outDetPkAtom.load();
        return proc.bDetPkAtom[source - 1].load();
    }
    float evalCurve (int s, float inDb) const
    {
        if (s == 0)
        {
            if (proc.pp.inOn->load() < 0.5f) return inDb;
            if (proc.pp.inAuto->load() > 0.5f)
            {
                const float str = 1.0f - (1.0f / std::max (1.001f, proc.pp.inRatio->load()));
                return mb5::clampf (inDb + mb5::clampf ((proc.pp.inTarget->load() - inDb) * str, -12.0f, 12.0f), -60.0f, 0.0f);
            }
            return inDb + mb5::gainComputer (inDb, proc.pp.inThresh->load(), proc.pp.inRatio->load(), 8.0f);
        }
        if (s == 6)
        {
            float y = inDb;
            if (proc.pp.outCompOn->load() > 0.5f)
                y += mb5::gainComputer (inDb, proc.pp.outThresh->load(), proc.pp.outRatio->load(), 6.0f);
            if (proc.pp.outLimitOn->load() > 0.5f)
                y = std::min (y, proc.pp.outCeil->load());
            return y;
        }
        const int b = s - 1;
        return inDb + mb5::gainComputer (inDb, proc.pp.bThresh[b]->load(), proc.pp.bRatio[b]->load(), proc.pp.bKnee[b]->load());
    }

    MB5Processor& proc;
    std::array<float, 60> levelHist {};
    std::array<std::pair<float, float>, 24> trail {};
    int trailIdx = 0;
};

// ---------- Help & Signal Flow Overlay ----------
class HelpOverlay : public juce::Component
{
public:
    std::function<void()> onClose;
    HelpOverlay()
    {
        closeBtn.onClick = [this]() { if (onClose) onClose(); };
        addAndMakeVisible (closeBtn);
    }

    void paint (juce::Graphics& g) override
    {
        g.fillAll (juce::Colour (0xb80a0d12));
        auto card = getCardBounds();
        g.setColour (juce::Colour (0xff192028));
        g.fillRoundedRectangle (card, 8.0f);
        g.setColour (kBorder.brighter (0.25f));
        g.drawRoundedRectangle (card, 8.0f, 1.5f);

        const float x = card.getX() + 26.0f;
        const float w = card.getWidth() - 52.0f;
        g.setColour (kText);
        g.setFont (uiFont (20.0f, true));
        g.drawText ("MB5  -  HELP & SIGNAL CHAIN", (int) x, (int) card.getY() + 18, (int) w - 80, 26, juce::Justification::left, false);
        g.setColour (kMuted);
        g.setFont (uiFont (11.5f));
        g.drawText ("Quick reference & routing map  |  Press ESC or click outside to close",
                    (int) x, (int) card.getY() + 44, (int) w - 80, 18, juce::Justification::left, false);

        // Signal flow diagram
        const float flowY = card.getY() + 74.0f;
        g.setColour (kCyan);
        g.setFont (uiFont (11.5f, true));
        g.drawText ("SIGNAL FLOW", (int) x, (int) flowY, 200, 16, juce::Justification::left, false);

        auto boxArea = juce::Rectangle<float> (x, flowY + 20.0f, w, 78.0f);
        g.setColour (kBox);
        g.fillRoundedRectangle (boxArea, 5.0f);
        g.setColour (kBorder);
        g.drawRoundedRectangle (boxArea, 5.0f, 1.0f);

        const char* nodes[] = { "INPUT\nTrim + Auto", "LR4\nCROSSOVER", "BAND 1-5\nRMS COMP", "ALL THRESH\nLINK OFFSET", "SUMMING\n+ MATCH", "OUTPUT\nComp + Limit", "OUT\nTP / LUFS" };
        const int n = 7;
        const float gap = 16.0f;
        const float bw = (w - 28.0f - gap * (n - 1)) / (float) n;
        for (int i = 0; i < n; ++i)
        {
            const float bx = boxArea.getX() + 14.0f + i * (bw + gap);
            const float by = boxArea.getY() + 16.0f;
            const auto nr = juce::Rectangle<float> (bx, by, bw, 46.0f);
            g.setColour (i == 3 ? kAmberBg : juce::Colour (0xff202833));
            g.fillRoundedRectangle (nr, 4.0f);
            g.setColour (i == 3 ? kAmber : kBlueEdge.withAlpha (0.65f));
            g.drawRoundedRectangle (nr, 4.0f, 1.0f);
            g.setColour (kText);
            g.setFont (uiFont (10.5f, true));
            g.drawFittedText (nodes[i], nr.toNearestInt().reduced (4), juce::Justification::centred, 2);
            if (i < n - 1)
            {
                const float ax0 = nr.getRight() + 2.0f, ax1 = nr.getRight() + gap - 2.0f, ay = nr.getCentreY();
                g.setColour (kMuted);
                g.drawArrow (juce::Line<float> (ax0, ay, ax1, ay), 1.4f, 5.0f, 5.0f);
            }
        }

        // 3 Reference columns
        const float colY = flowY + 114.0f;
        const float cw = (w - 32.0f) / 3.0f;
        g.setColour (kCyan);
        g.setFont (uiFont (11.5f, true));
        g.drawText ("GENERAL & INPUT", (int) x, (int) colY, (int) cw, 16, juce::Justification::left, false);
        g.drawText ("BANDS, LINK & ANALYZERS", (int) (x + cw + 16), (int) colY, (int) cw, 16, juce::Justification::left, false);
        g.drawText ("PARAMS, OUTPUT & MOUSE", (int) (x + 2 * (cw + 16)), (int) colY, (int) cw, 16, juce::Justification::left, false);

        const juce::String c1 =
            "- BYPASS: Clean hard bypass (red).\n"
            "- Undo / Redo / Reset: Full parameter history.\n"
            "- A / B / C / D: Instant compare slots (right-click a slot to copy current settings into it).\n"
            "- Presets: Load factory/user XML. Save overwrites current, '+' creates a new preset, delete lives inside dropdown.\n"
            "- DELTA: Auditions Processed minus Dry (difference only). Shows RMS or LUFS diff.\n"
            "- INPUT On/Auto: RMS auto-leveler pulls signal to Target with noise-floor freeze (-50 dB) and peak safety guard. Turn Auto off to use Thresh.";

        const juce::String c2 =
            "- ALL THRESH / LINK: Amber bar shifts all 5 band thresholds together while keeping offsets. Drag any band triangle while LINK is on to move all 5.\n"
            "- BAND 1-5: Phase-coherent LR4 split. Cyan = RMS, bright tick = Peak, amber bar = GR. Solo / Byp per band.\n"
            "- CROSSOVER & SPECTRUM: Drag 4 dividers (hard stop, no overlap). Independent IN / OUT FFT toggles; OFF hides spectrum.\n"
            "- TRANSFER CURVE: Pick IN / BAND N / OUT. Switch CURVE (live RMS dot + peak ring), HIST (input histogram), or HISTORY (scrolling GR ribbon).";

        const juce::String c3 =
            "- 1-5 / Common: Ratio, Knee, Type (RMS / Peak / Opto), Gain, Attack, Release, TCR (crest-adaptive release), RMS Win (10-500 ms). Common shows all 5 bands in one matrix.\n"
            "- OUTPUT: Comp (Thresh/Ratio/Atk/Rel), Limit (Ceil brickwall catches spikes after RMS bands), Match (auto RMS match to input), Gain.\n"
            "- Meters: PK, RMS, LUFS-M/S/I, and True Peak (4x interpolated). Click readout box to reset PK & LUFS-I.\n"
            "- Mouse: LMB drag up/down, Shift+Drag fine, Double-click default, RMB type exact value (supports comma, k, dB, Hz, ms).";

        g.setColour (kText.withAlpha (0.88f));
        g.setFont (uiFont (11.2f));
        const int colH = (int) (card.getBottom() - colY - 56.0f);
        g.drawFittedText (c1, (int) x, (int) colY + 22, (int) cw, colH, juce::Justification::topLeft, 30);
        g.drawFittedText (c2, (int) (x + cw + 16), (int) colY + 22, (int) cw, colH, juce::Justification::topLeft, 30);
        g.drawFittedText (c3, (int) (x + 2 * (cw + 16)), (int) colY + 22, (int) cw, colH, juce::Justification::topLeft, 30);

        g.setColour (kBorder);
        g.drawHorizontalLine ((int) card.getBottom() - 34, x, x + w);
        g.setColour (kMuted);
        g.setFont (monoFont (10.5f));
        g.drawText ("Inspired by Sonitus Multiband  |  1x lightweight mode", (int) x, (int) card.getBottom() - 28, (int) (w * 0.6f), 20, juce::Justification::left, false);
        g.drawText ("MB5 v1.0.0  •  RMK Mykolaiv", (int) (x + w * 0.6f), (int) card.getBottom() - 28, (int) (w * 0.4f), 20, juce::Justification::right, false);
    }

    void resized() override
    {
        auto c = getCardBounds();
        closeBtn.setBounds ((int) c.getRight() - 78, (int) c.getY() + 18, 54, 28);
    }

    void mouseDown (const juce::MouseEvent& e) override
    {
        if (!getCardBounds().contains (e.position) && onClose) onClose();
    }

private:
    juce::Rectangle<float> getCardBounds() const
    {
        return getLocalBounds().toFloat().reduced (86.0f, 58.0f);
    }
    FlatBtn closeBtn { "[X]", kAmberBg, kAmber, kAmber };
};

} // namespace mb5ui

// =========================================================================
//                              MB5Editor
// =========================================================================
class MB5Editor : public juce::AudioProcessorEditor, private juce::Timer
{
public:
    explicit MB5Editor (MB5Processor& p)
        : AudioProcessorEditor (&p), proc (p), xoverView (p), transferView (p)
    {
        
        setWantsKeyboardFocus (true);
        proc.uiActive.store (true, std::memory_order_release);

        auto addToggle = [this] (mb5ui::FlatBtn& b, const juce::String& id, int modeChoice = -1)
        {
            b.onClick = [this, id, modeChoice]()
            {
                if (modeChoice >= 0) { proc.setParamNorm (id, (float) modeChoice); return; }
                const bool cur = proc.apvts.getRawParameterValue (id)->load() > 0.5f;
                proc.setParamNorm (id, cur ? 0.0f : 1.0f);
            };
            addAndMakeVisible (b);
        };

        // Header bar
        addToggle (btnBypass, "bypass");
        btnUndo.onClick = [this]() { proc.undoManager.undo(); };
        btnRedo.onClick = [this]() { proc.undoManager.redo(); };
        btnReset.onClick = [this]() { proc.resetAllParams(); };
        addAndMakeVisible (btnUndo); addAndMakeVisible (btnRedo); addAndMakeVisible (btnReset);

        for (int s = 0; s < 4; ++s)
        {
            slotBtns[s] = std::make_unique<mb5ui::FlatBtn> (juce::String::charToString ((juce::juce_wchar) ('A' + s)), mb5ui::kBlueBg, mb5ui::kBlueEdge, mb5ui::kText);
            slotBtns[s]->onClick = [this, s]() { proc.switchSlot (s); };
            slotBtns[s]->onRightClick = [this, s]() { proc.copyCurrentToSlot (s); };
            addAndMakeVisible (*slotBtns[s]);
        }

        btnPreset.onClick = [this]() { showPresetMenu(); };
        btnSave.onClick = [this]()
        {
            auto users = proc.getUserPresetNames();
            if (users.contains (proc.currentPresetName)) proc.saveUserPreset (proc.currentPresetName);
            else openSaveAsBox();
        };
        btnAdd.onClick = [this]() { openSaveAsBox(); };
        addAndMakeVisible (btnPreset); addAndMakeVisible (btnSave); addAndMakeVisible (btnAdd);

        addToggle (btnDelta, "delta");
        btnDeltaMode.onClick = [this]() { proc.setParamNorm ("deltaMode", proc.pp.deltaMode->load() > 0.5f ? 0.0f : 1.0f); };
        addAndMakeVisible (btnDeltaMode);

        btnHelp.onClick = [this]() { toggleHelp(); };
        btnHelp.setFontSize (11.5f, true);
        addAndMakeVisible (btnHelp);

        // INPUT column
        inThrBox.bindParam (proc.apvts, "inThresh"); inThrBox.amberAccent = true;
        inTargetBox.bindParam (proc.apvts, "inTarget");
        inRatioBox.bindParam (proc.apvts, "inRatio");
        inAtkBox.bindParam (proc.apvts, "inAtk");
        inRelBox.bindParam (proc.apvts, "inRel");
        inGainBox.bindParam (proc.apvts, "inGain");
        addAndMakeVisible (inThrBox); addAndMakeVisible (inMeter); addAndMakeVisible (inMeterModeBtn);
        inMeterModeBtn.onClick = [this]() { proc.setParamNorm ("inMeterMode", proc.pp.inMeterMode->load() > 0.5f ? 0.0f : 1.0f); };
        addToggle (btnInOn, "inOn"); addToggle (btnInAuto, "inAuto");
        addAndMakeVisible (inTargetBox); addAndMakeVisible (inRatioBox);
        addAndMakeVisible (inAtkBox); addAndMakeVisible (inRelBox); addAndMakeVisible (inGainBox);
        inMeter.onThrBegin = [this]() { if (auto* pm = proc.apvts.getParameter ("inThresh")) pm->beginChangeGesture(); };
        inMeter.onThrDrag  = [this] (float v) { proc.setParamNorm ("inThresh", v); };
        inMeter.onThrEnd   = [this]() { if (auto* pm = proc.apvts.getParameter ("inThresh")) pm->endChangeGesture(); };

        // ALL THRESH / LINK bar
        addToggle (btnLink, "linkThresh");
        btnLink.setFontSize (10.5f, true);
        allThrSlider.getNorm = [this]() { return (proc.getMeanBandThresh() + 60.0f) / 60.0f; };
        allThrSlider.setNorm = [this] (float n) { proc.shiftAllBandThreshToMean (-60.0f + n * 60.0f); };
        allThrBox.getValue   = [this]() { return proc.getMeanBandThresh(); };
        allThrBox.setValue   = [this] (float v) { proc.shiftAllBandThreshToMean (v); };
        allThrBox.amberAccent = true;
        addAndMakeVisible (btnLink); addAndMakeVisible (allThrSlider); addAndMakeVisible (allThrBox);

        // 5 BANDS
        for (int b = 0; b < 5; ++b)
        {
            bThrBox[b] = std::make_unique<mb5ui::NumBox> (-60.0f, 0.0f, -15.0f, 0.1f, [] (float v) { return mb5ui::fmtDb (v); });
            bThrBox[b]->amberAccent = true;
            bThrBox[b]->getValue = [this, b]() { return proc.pp.bThresh[b]->load(); };
            bThrBox[b]->setValue = [this, b] (float v) { proc.applyBandThreshWithLink (b, v); };
            addAndMakeVisible (*bThrBox[b]);

            bMeter[b] = std::make_unique<mb5ui::MeterView>();
            bMeter[b]->onThrDrag = [this, b] (float v) { proc.applyBandThreshWithLink (b, v); };
            addAndMakeVisible (*bMeter[b]);

            bGainBox[b] = std::make_unique<mb5ui::NumBox> (-24.0f, 24.0f, 0.0f, 0.1f, [] (float v) { return mb5ui::fmtDb (v, true); });
            bGainBox[b]->bindParam (proc.apvts, mb5::bandId (b, "gain"));
            addAndMakeVisible (*bGainBox[b]);

            bSoloBtn[b] = std::make_unique<mb5ui::FlatBtn> ("Solo", mb5ui::kAmberBg, mb5ui::kAmber, mb5ui::kAmber);
            bBypBtn[b]  = std::make_unique<mb5ui::FlatBtn> ("Byp",  juce::Colour (0xff4d2320), mb5ui::kRed, mb5ui::kText);
            addToggle (*bSoloBtn[b], mb5::bandId (b, "solo"));
            addToggle (*bBypBtn[b],  mb5::bandId (b, "byp"));
        }

        // Crossover & Spectrum
        addAndMakeVisible (xoverView);
        btnSpecIn.onClick  = [this]() { xoverView.showIn  = !xoverView.showIn;  repaint(); };
        btnSpecOut.onClick = [this]() { xoverView.showOut = !xoverView.showOut; repaint(); };
        btnSpecOff.onClick = [this]() { xoverView.showIn = false; xoverView.showOut = false; repaint(); };
        addAndMakeVisible (btnSpecIn); addAndMakeVisible (btnSpecOut); addAndMakeVisible (btnSpecOff);
        const float defXo[4] = { 80.0f, 324.0f, 1262.0f, 5024.0f };
        for (int k = 0; k < 4; ++k)
        {
            xoBox[k] = std::make_unique<mb5ui::NumBox> (30.0f, 14000.0f, defXo[k], 1.0f, [] (float v) { return mb5ui::fmtFreq (v); });
            xoBox[k]->bindParam (proc.apvts, "xover" + juce::String (k));
            addAndMakeVisible (*xoBox[k]);
        }

        // Transfer Curve
        addAndMakeVisible (transferView);
        btnTrIn.onClick   = [this]() { transferView.source = 0; repaint(); };
        btnTrBand.onClick = [this]() { transferView.source = activeTab < 5 ? (activeTab + 1) : 1; repaint(); };
        btnTrOut.onClick  = [this]() { transferView.source = 6; repaint(); };
        btnTrCurve.onClick = [this]() { transferView.mode = 0; repaint(); };
        btnTrHist.onClick  = [this]() { transferView.mode = 1; repaint(); };
        btnTrHisto.onClick = [this]() { transferView.mode = 2; repaint(); };
        addAndMakeVisible (btnTrIn); addAndMakeVisible (btnTrBand); addAndMakeVisible (btnTrOut);
        addAndMakeVisible (btnTrCurve); addAndMakeVisible (btnTrHist); addAndMakeVisible (btnTrHisto);

        // Tabs 1..5 | Common
        for (int t = 0; t < 6; ++t)
        {
            tabBtns[t] = std::make_unique<mb5ui::FlatBtn> (t < 5 ? juce::String (t + 1) : "Common", mb5ui::kBlueBg, mb5ui::kCyan, juce::Colours::white);
            tabBtns[t]->onClick = [this, t]() { selectTab (t); };
            addAndMakeVisible (*tabBtns[t]);
        }
        addAndMakeVisible (pRatioBox); addAndMakeVisible (pKneeBox); addAndMakeVisible (pTypeBtn);
        addAndMakeVisible (pGainBox);  addAndMakeVisible (pAtkBox);  addAndMakeVisible (pRelBox);
        addAndMakeVisible (pRatioSld); addAndMakeVisible (pKneeSld); addAndMakeVisible (pGainSld);
        addAndMakeVisible (pAtkSld);   addAndMakeVisible (pRelSld);
        addToggle (btnTcr, "tcr");
        pRmsWinBox.bindParam (proc.apvts, "rmsWin");
        addAndMakeVisible (pRmsWinBox);
        pTypeBtn.onClick = [this]()
        {
            if (activeTab >= 5) return;
            const int nxt = ((int) std::round (proc.pp.bType[activeTab]->load()) + 1) % 3;
            proc.setParamNorm (mb5::bandId (activeTab, "type"), (float) nxt);
        };

        // Common matrix boxes (6 rows x 5 bands)
        const char* keys[6] = { "ratio", "knee", "type", "gain", "atk", "rel" };
        for (int r = 0; r < 6; ++r)
        {
            for (int b = 0; b < 5; ++b)
            {
                if (r == 2)
                {
                    matType[b] = std::make_unique<mb5ui::FlatBtn> ("RMS", mb5ui::kBlueBg, mb5ui::kBlueEdge, mb5ui::kText);
                    matType[b]->setFontSize (9.5f);
                    matType[b]->onClick = [this, b]()
                    {
                        const int nxt = ((int) std::round (proc.pp.bType[b]->load()) + 1) % 3;
                        proc.setParamNorm (mb5::bandId (b, "type"), (float) nxt);
                    };
                    addChildComponent (*matType[b]);
                }
                else
                {
                    auto fmt = [r] (float v) -> juce::String {
                        if (r == 0) return juce::String (v, 1);
                        if (r == 1) return juce::String (v, 0);
                        if (r == 3) return (v > 0.05f ? "+" : "") + juce::String (v, 1);
                        return v >= 100.0f ? juce::String (v, 0) : juce::String (v, 1);
                    };
                    matBox[r][b] = std::make_unique<mb5ui::NumBox> (0.0f, 1.0f, 0.0f, 0.1f, fmt);
                    matBox[r][b]->showSteppers = false;
                    matBox[r][b]->bindParam (proc.apvts, mb5::bandId (b, keys[r]));
                    addChildComponent (*matBox[r][b]);
                }
            }
        }

        // OUTPUT column
        outThrBox.bindParam (proc.apvts, "outThresh"); outThrBox.amberAccent = true;
        outRatioBox.bindParam (proc.apvts, "outRatio");
        outAtkBox.bindParam (proc.apvts, "outAtk");
        outRelBox.bindParam (proc.apvts, "outRel");
        outCeilBox.bindParam (proc.apvts, "outCeil");
        outGainBox.bindParam (proc.apvts, "outGain");
        addAndMakeVisible (outThrBox); addAndMakeVisible (outMeter); addAndMakeVisible (outMeterModeBtn);
        outMeterModeBtn.onClick = [this]() { proc.setParamNorm ("outMeterMode", proc.pp.outMeterMode->load() > 0.5f ? 0.0f : 1.0f); };
        addToggle (btnOutComp, "outCompOn"); addToggle (btnOutLimit, "outLimitOn"); addToggle (btnOutMatch, "outMatch");
        addAndMakeVisible (outRatioBox); addAndMakeVisible (outAtkBox); addAndMakeVisible (outRelBox);
        addAndMakeVisible (outCeilBox);  addAndMakeVisible (outGainBox);
        outMeter.onThrBegin = [this]() { if (auto* pm = proc.apvts.getParameter ("outThresh")) pm->beginChangeGesture(); };
        outMeter.onThrDrag  = [this] (float v) { proc.setParamNorm ("outThresh", v); };
        outMeter.onThrEnd   = [this]() { if (auto* pm = proc.apvts.getParameter ("outThresh")) pm->endChangeGesture(); };

        // Help overlay
        helpOverlay.onClose = [this]() { helpOverlay.setVisible (false); repaint(); };
        addChildComponent (helpOverlay);

        selectTab (1); // start on Band 2
        juce::MessageManager::callAsync ([safeThis = juce::Component::SafePointer<MB5Editor> (this)]()
{
    if (safeThis != nullptr)
        safeThis->startTimerHz (30);
});
        setSize (1160, 680);
    }

    ~MB5Editor() override
    {
        stopTimer();
        proc.uiActive.store (false, std::memory_order_release);
    }

    bool keyPressed (const juce::KeyPress& key) override
    {
        if (key == juce::KeyPress::escapeKey && helpOverlay.isVisible())
        {
            helpOverlay.setVisible (false);
            repaint();
            return true;
        }
        return false;
    }

    void mouseDown (const juce::MouseEvent& e) override
    {
        const bool clickBandHeader = (e.y >= 86 && e.y <= 112);
        if (clickBandHeader)
        {
            for (int b = 0; b < 5; ++b)
            {
                const int bx = 148 + b * 106;
                if (e.x >= bx && e.x < bx + 100) { selectTab (b); return; }
            }
        }
        if (inReadoutRect.contains (e.getPosition()) || outReadoutRect.contains (e.getPosition()))
        {
            inPkHold = -100.0f; outPkHold = -100.0f; truePkHold = -100.0f;
            proc.resetLufsIntegrated();
            repaint();
        }
    }

    void paint (juce::Graphics& g) override
    {return;
        g.fillAll (mb5ui::kBg);
        g.setColour (juce::Colour (0xff191e26));
        g.fillRect (0, 0, getWidth(), 44);
        g.setColour (mb5ui::kBorder);
        g.drawHorizontalLine (44, 0.0f, (float) getWidth());

        // Plain MB5 title (no icon)
        g.setColour (mb5ui::kText);
        g.setFont (mb5ui::uiFont (22.0f, true));
        g.drawText ("MB5", 14, 8, 66, 28, juce::Justification::centredLeft, false);

        // DELTA numeric diff box
        g.setColour (mb5ui::kBox);
        g.fillRoundedRectangle (812.0f, 10.0f, 64.0f, 24.0f, 3.0f);
        g.setColour (mb5ui::kBorder);
        g.drawRoundedRectangle (812.0f, 10.0f, 64.0f, 24.0f, 3.0f, 1.0f);
        const float dVal = (proc.pp.deltaMode->load() > 0.5f) ? proc.deltaLufsDb.load() : proc.deltaRmsDb.load();
        g.setColour (mb5ui::kText);
        g.setFont (mb5ui::monoFont (11.0f));
        g.drawText (mb5ui::fmtDb (dVal, true), 812, 10, 64, 24, juce::Justification::centred, false);

        auto panel = [&] (juce::Rectangle<int> r) {
            g.setColour (mb5ui::kPanel);
            g.fillRoundedRectangle (r.toFloat(), 5.0f);
            g.setColour (mb5ui::kBorder);
            g.drawRoundedRectangle (r.toFloat().reduced (0.5f), 5.0f, 1.0f);
        };

        // INPUT & OUTPUT cards
        panel ({ 8, 50, 132, 602 });
        panel ({ 1020, 50, 132, 602 });
        g.setColour (mb5ui::kText); g.setFont (mb5ui::uiFont (11.5f, true));
        g.drawText ("INPUT",  8, 54, 132, 18, juce::Justification::centred, false);
        g.drawText ("OUTPUT", 1020, 54, 132, 18, juce::Justification::centred, false);

        // GR pills
        auto drawGrPill = [&] (int x, int y, int w, int h, float gr) {
            g.setColour (mb5ui::kBox);
            g.fillRoundedRectangle ((float) x, (float) y, (float) w, (float) h, 3.0f);
            g.setColour (mb5ui::kAmber.withAlpha (0.55f));
            g.drawRoundedRectangle ((float) x + 0.5f, (float) y + 0.5f, (float) w - 1.0f, (float) h - 1.0f, 3.0f, 1.0f);
            g.setColour (mb5ui::kAmber);
            g.setFont (mb5ui::monoFont (10.0f));
            g.drawText ("GR: " + mb5ui::fmtDb (gr, gr > 0.05f), x, y, w, h, juce::Justification::centred, false);
        };
        drawGrPill (16, 364, 116, 20, proc.inGrDb.load());
        drawGrPill (1028, 364, 116, 20, proc.outGrDb.load());

        // Labels for INPUT / OUTPUT control rows
        g.setColour (mb5ui::kMuted); g.setFont (mb5ui::uiFont (10.5f));
        const char* inLbls[5]  = { "Target", "Ratio", "Attack", "Release", "Gain" };
        const char* outLbls[5] = { "Ratio", "Attack", "Release", "Ceil", "Gain" };
        for (int i = 0; i < 5; ++i)
        {
            g.drawText (inLbls[i],  16, 446 + i * 25, 48, 22, juce::Justification::left, false);
            g.drawText (outLbls[i], 1028, 446 + i * 25, 48, 22, juce::Justification::left, false);
        }

        // Readout boxes (IN + OUT)
        auto drawReadout = [&] (juce::Rectangle<int> r, const juce::StringArray& lines) {
            g.setColour (mb5ui::kBox);
            g.fillRoundedRectangle (r.toFloat(), 3.0f);
            g.setColour (mb5ui::kBorder);
            g.drawRoundedRectangle (r.toFloat().reduced (0.5f), 3.0f, 1.0f);
            g.setFont (mb5ui::monoFont (9.3f));
            for (int i = 0; i < lines.size(); ++i)
            {
                g.setColour (i == 0 && lines[i].contains ("+") ? mb5ui::kRed : (i < 2 ? mb5ui::kText : mb5ui::kMuted));
                g.drawText (lines[i], r.getX() + 5, r.getY() + 3 + i * 13, r.getWidth() - 10, 13, juce::Justification::left, false);
            }
        };
        drawReadout (inReadoutRect, {
            "PK: " + mb5ui::fmtDb (inPkHold),
            "RMS: " + mb5ui::fmtDb (0.5f * (proc.inRmsL.load() + proc.inRmsR.load())),
            "LUFS-M: " + juce::String (proc.inLufsM.load(), 1),
            "LUFS-S: " + juce::String (proc.inLufsS.load(), 1),
            "LUFS-I: " + juce::String (proc.inLufsI.load(), 1)
        });
        drawReadout (outReadoutRect, {
            "PK: " + mb5ui::fmtDb (outPkHold),
            "RMS: " + mb5ui::fmtDb (0.5f * (proc.outRmsL.load() + proc.outRmsR.load())),
            "LUFS-M: " + juce::String (proc.outLufsM.load(), 1),
            "LUFS-S: " + juce::String (proc.outLufsS.load(), 1),
            "True Peak: " + mb5ui::fmtDb (truePkHold)
        });

        // ALL THRESH / LINK bar
        panel ({ 148, 50, 524, 30 });
        g.setColour (mb5ui::kMuted); g.setFont (mb5ui::uiFont (10.0f, true));
        g.drawText ("ALL THRESH / LINK", 156, 50, 114, 30, juce::Justification::left, false);
        g.drawText ("THR", 544, 50, 28, 30, juce::Justification::right, false);

        // 5 BAND panels
        const bool linked = proc.pp.linkThresh->load() > 0.5f;
        for (int b = 0; b < 5; ++b)
        {
            const juce::Rectangle<int> br (148 + b * 106, 86, 100, 296);
            panel (br);
            if (activeTab == b)
            {
                g.setColour (mb5ui::kCyan.withAlpha (0.85f));
                g.drawRoundedRectangle (br.toFloat().reduced (0.5f), 5.0f, 1.4f);
            }
            if (linked)
            {
                g.setColour (mb5ui::kAmber);
                g.fillRect (br.getX() + 6, br.getY(), br.getWidth() - 12, 2);
            }
            g.setColour (mb5ui::kText); g.setFont (mb5ui::uiFont (11.0f, true));
            g.drawText ("BAND " + juce::String (b + 1), br.getX(), br.getY() + 4, br.getWidth(), 18, juce::Justification::centred, false);
            drawGrPill (br.getX() + 8, br.getY() + 209, br.getWidth() - 16, 18, proc.bGrAtom[b].load());
        }

        // CROSSOVER & SPECTRUM panel
        panel ({ 148, 390, 524, 262 });
        g.setColour (mb5ui::kText); g.setFont (mb5ui::uiFont (11.0f, true));
        g.drawText ("CROSSOVER & SPECTRUM", 158, 394, 220, 20, juce::Justification::left, false);
        const char* xoLbls[4] = { "Low:", "LowMid:", "HighMid:", "High:" };
        for (int k = 0; k < 4; ++k)
        {
            g.setColour (mb5ui::kMuted); g.setFont (mb5ui::uiFont (10.0f));
            g.drawText (xoLbls[k], 154 + k * 129, 622, 48, 24, juce::Justification::right, false);
        }

        // TRANSFER CURVE panel
        panel ({ 680, 50, 332, 332 });
        g.setColour (mb5ui::kText); g.setFont (mb5ui::uiFont (11.0f, true));
        g.drawText ("TRANSFER CURVE", 680, 54, 332, 18, juce::Justification::centred, false);

        // PARAMS / COMMON panel
        panel ({ 680, 390, 332, 262 });
        if (activeTab < 5)
        {
            const char* pLbls[6] = { "Ratio", "Knee", "Type", "Gain", "Attack", "Release" };
            g.setColour (mb5ui::kMuted); g.setFont (mb5ui::uiFont (11.0f));
            for (int i = 0; i < 6; ++i)
                g.drawText (pLbls[i], 692, 428 + i * 26, 52, 22, juce::Justification::left, false);
            g.drawText ("TCR:", 692, 590, 34, 24, juce::Justification::left, false);
            g.drawText ("RMS Win:", 812, 590, 62, 24, juce::Justification::right, false);
            g.setFont (mb5ui::uiFont (9.8f));
            g.drawText ("RMB: type value  |  Shift+Drag: fine  |  DblClick: default", 688, 624, 316, 18, juce::Justification::centred, false);
        }
        else
        {
            g.setColour (mb5ui::kMuted); g.setFont (mb5ui::monoFont (10.0f, true));
            for (int b = 0; b < 5; ++b)
                g.drawText (juce::String (b + 1), 720 + b * 56, 424, 54, 16, juce::Justification::centred, false);
            const char* rowL[6] = { "Ra", "Kn", "Ty", "Ga", "At", "Re" };
            for (int r = 0; r < 6; ++r)
                g.drawText (rowL[r], 690, 442 + r * 24, 28, 22, juce::Justification::left, false);
            g.setFont (mb5ui::uiFont (10.0f));
            g.drawText ("TCR:", 692, 594, 34, 24, juce::Justification::left, false);
            g.drawText ("RMS Win:", 812, 594, 62, 24, juce::Justification::right, false);
        }

        // Bottom status bar
        g.setColour (mb5ui::kBorder);
        g.drawHorizontalLine (656, 0.0f, (float) getWidth());
        g.setColour (mb5ui::kMuted.withAlpha (0.85f));
        g.setFont (mb5ui::monoFont (9.8f));
        const juce::String srStr = juce::String (proc.currentSrHz.load() / 1000.0f, 1) + " kHz";
        g.drawText ("MB5  •  5-BAND RMS COMPRESSOR  •  VST3 x64  •  " + srStr + "  •  INSPIRED BY SONITUS MULTIBAND",
                    12, 657, 940, 22, juce::Justification::left, false);
        g.drawText ("RMK Mykolaiv", getWidth() - 150, 657, 138, 22, juce::Justification::right, false);
    }

    void resized() override
    {
        // Header
        btnBypass.setBounds (86, 10, 68, 24);
        btnUndo.setBounds   (162, 10, 48, 24);
        btnRedo.setBounds   (212, 10, 48, 24);
        btnReset.setBounds  (262, 10, 50, 24);
        for (int s = 0; s < 4; ++s) if (slotBtns[s]) slotBtns[s]->setBounds (322 + s * 28, 10, 27, 24);
        btnPreset.setBounds (444, 10, 228, 24);
        btnSave.setBounds   (676, 10, 28, 24);
        btnAdd.setBounds    (706, 10, 28, 24);
        btnDelta.setBounds  (746, 10, 64, 24);
        btnDeltaMode.setBounds (878, 10, 76, 24);
        btnHelp.setBounds   (getWidth() - 86, 10, 74, 24);

        // INPUT column
        inThrBox.setBounds (16, 74, 116, 24);
        inMeter.setBounds  (12, 104, 124, 256);
        inMeterModeBtn.setBounds (16, 388, 116, 22);
        btnInOn.setBounds  (16, 416, 56, 24);
        btnInAuto.setBounds(76, 416, 56, 24);
        inTargetBox.setBounds (64, 446, 68, 22);
        inRatioBox.setBounds  (64, 471, 68, 22);
        inAtkBox.setBounds    (64, 496, 68, 22);
        inRelBox.setBounds    (64, 521, 68, 22);
        inGainBox.setBounds   (64, 546, 68, 22);
        inReadoutRect = { 14, 574, 120, 70 };

        // ALL THRESH / LINK bar
        btnLink.setBounds      (276, 55, 48, 20);
        allThrSlider.setBounds (332, 55, 204, 20);
        allThrBox.setBounds (576, 54, 88, 22);

        // BAND 1..5
         for (int b = 0; b < 5; ++b)
         {
            const int x = 148 + b * 106;
            if (bThrBox[b]) bThrBox[b]->setBounds (x + 8, 110, 84, 22);
            if (bMeter[b]) bMeter[b]->setBounds (x + 4, 136, 92, 156);
            if (bGainBox[b]) bGainBox[b]->setBounds (x + 8, 317, 84, 22);
            if (bSoloBtn[b]) bSoloBtn[b]->setBounds (x + 8, 346, 40, 24);
            if (bBypBtn[b]) bBypBtn[b]->setBounds (x + 52, 346, 40, 24);
        } 

        // CROSSOVER & SPECTRUM
        btnSpecIn.setBounds  (530, 394, 42, 20);
        btnSpecOut.setBounds (576, 394, 44, 20);
        btnSpecOff.setBounds (624, 394, 40, 20);
        xoverView.setBounds  (154, 418, 512, 198);
        for (int k = 0; k < 4; ++k) xoBox[k]->setBounds (206 + k * 129, 622, 72, 24);

        // TRANSFER CURVE
        btnTrIn.setBounds    (690, 76, 36, 20);
        btnTrBand.setBounds  (729, 76, 56, 20);
        btnTrOut.setBounds   (788, 76, 40, 20);
        btnTrCurve.setBounds (848, 76, 52, 20);
        btnTrHist.setBounds  (903, 76, 42, 20);
        btnTrHisto.setBounds (948, 76, 54, 20);
        transferView.setBounds (688, 102, 316, 272);

        // Tabs 1..5 | Common
        for (int t = 0; t < 5; ++t) tabBtns[t]->setBounds (680 + t * 46, 390, 45, 28);
        tabBtns[5]->setBounds (910, 390, 102, 28);

        // Selected band controls
        pRatioBox.setBounds (744, 428, 76, 22); pRatioSld.setBounds (826, 428, 174, 22);
        pKneeBox.setBounds  (744, 454, 76, 22); pKneeSld.setBounds  (826, 454, 174, 22);
        pTypeBtn.setBounds  (744, 480, 120, 22);
        pGainBox.setBounds  (744, 506, 76, 22); pGainSld.setBounds  (826, 506, 174, 22);
        pAtkBox.setBounds   (744, 532, 76, 22); pAtkSld.setBounds   (826, 532, 174, 22);
        pRelBox.setBounds   (744, 558, 76, 22); pRelSld.setBounds   (826, 558, 174, 22);
        btnTcr.setBounds    (728, 592, 62, 24);
        pRmsWinBox.setBounds(880, 592, 84, 24);

        // Common matrix
        for (int r = 0; r < 6; ++r)
            for (int b = 0; b < 5; ++b)
            {
                if (r == 2) matType[b]->setBounds (720 + b * 56, 442 + r * 24, 52, 21);
                else matBox[r][b]->setBounds (720 + b * 56, 442 + r * 24, 52, 21);
            }

        // OUTPUT column
        outThrBox.setBounds  (1028, 74, 116, 24);
        outMeter.setBounds   (1024, 104, 124, 256);
        outMeterModeBtn.setBounds (1028, 388, 116, 22);
        btnOutComp.setBounds (1028, 416, 38, 24);
        btnOutLimit.setBounds(1068, 416, 36, 24);
        btnOutMatch.setBounds(1106, 416, 38, 24);
        outRatioBox.setBounds (1076, 446, 68, 22);
        outAtkBox.setBounds   (1076, 471, 68, 22);
        outRelBox.setBounds   (1076, 496, 68, 22);
        outCeilBox.setBounds  (1076, 521, 68, 22);
        outGainBox.setBounds  (1076, 546, 68, 22);
        outReadoutRect = { 1026, 574, 120, 70 };

        helpOverlay.setBounds (getLocalBounds());
    }

private:
    void timerCallback() override
    {
        btnBypass.setActive (proc.pp.bypass->load() > 0.5f);
        btnDelta.setActive  (proc.pp.delta->load() > 0.5f);
        btnDeltaMode.setText (proc.pp.deltaMode->load() > 0.5f ? "LUFS / RMS" : "RMS / LUFS");
        btnDeltaMode.setActive (true);
        btnPreset.setText (proc.currentPresetName + "  v");
        for (int s = 0; s < 4; ++s) slotBtns[s]->setActive (proc.getActiveSlot() == s);
        btnHelp.setActive (helpOverlay.isVisible());

        // IN meter
        const bool inAuto = proc.pp.inAuto->load() > 0.5f;
        const bool inLufs = proc.pp.inMeterMode->load() > 0.5f;
        btnInOn.setActive (proc.pp.inOn->load() > 0.5f);
        btnInAuto.setActive (inAuto);
        inMeterModeBtn.setText (inLufs ? "LUFS-M" : "RMS");
        inMeterModeBtn.setActive (inLufs);
        inMeter.rmsL = inLufs ? proc.inLufsM.load() : proc.inRmsL.load();
        inMeter.rmsR = inLufs ? proc.inLufsM.load() : proc.inRmsR.load();
        inMeter.pkL = proc.inPkL.load(); inMeter.pkR = proc.inPkR.load();
        inMeter.grDb = proc.inGrDb.load(); inMeter.bipolarGr = inAuto;
        inMeter.thrDb = proc.pp.inThresh->load(); inMeter.dimThresh = inAuto;
        inPkHold = std::max (inPkHold, std::max (inMeter.pkL, inMeter.pkR));
        inMeter.repaint();

        // OUT meter
        const bool outLufs = proc.pp.outMeterMode->load() > 0.5f;
        btnOutComp.setActive  (proc.pp.outCompOn->load() > 0.5f);
        btnOutLimit.setActive (proc.pp.outLimitOn->load() > 0.5f);
        btnOutMatch.setActive (proc.pp.outMatch->load() > 0.5f);
        outMeterModeBtn.setText (outLufs ? "LUFS-M" : "RMS");
        outMeterModeBtn.setActive (outLufs);
        outMeter.rmsL = outLufs ? proc.outLufsM.load() : proc.outRmsL.load();
        outMeter.rmsR = outLufs ? proc.outLufsM.load() : proc.outRmsR.load();
        outMeter.pkL = proc.outPkL.load(); outMeter.pkR = proc.outPkR.load();
        outMeter.grDb = proc.outGrDb.load(); outMeter.thrDb = proc.pp.outThresh->load();
        outPkHold = std::max (outPkHold, std::max (outMeter.pkL, outMeter.pkR));
        truePkHold = std::max (truePkHold, proc.outTruePeakDb.load());
        outMeter.repaint();

        // LINK + 5 BAND meters
        btnLink.setActive (proc.pp.linkThresh->load() > 0.5f);
        allThrSlider.repaint(); allThrBox.repaint();
        btnTcr.setActive (proc.pp.tcr->load() > 0.5f);
        const char* typeNames[3] = { "RMS", "Peak", "Opto" };
        if (activeTab < 5) pTypeBtn.setText (typeNames[juce::jlimit (0, 2, (int) std::round (proc.pp.bType[activeTab]->load()))]);
        for (int b = 0; b < 5; ++b)
        {
            bMeter[b]->rmsL = proc.bRmsLAtom[b].load();
            bMeter[b]->rmsR = proc.bRmsRAtom[b].load();
            bMeter[b]->pkL  = proc.bPkLAtom[b].load();
            bMeter[b]->pkR  = proc.bPkRAtom[b].load();
            bMeter[b]->grDb = proc.bGrAtom[b].load();
            bMeter[b]->thrDb = proc.pp.bThresh[b]->load();
            bMeter[b]->repaint();
            bThrBox[b]->repaint(); bGainBox[b]->repaint();
            bSoloBtn[b]->setActive (proc.pp.bSolo[b]->load() > 0.5f);
            bBypBtn[b]->setActive  (proc.pp.bByp[b]->load() > 0.5f);
            matType[b]->setText (typeNames[juce::jlimit (0, 2, (int) std::round (proc.pp.bType[b]->load()))]);
        }

        // Analyzers
        btnSpecIn.setActive  (xoverView.showIn);
        btnSpecOut.setActive (xoverView.showOut);
        btnSpecOff.setActive (!xoverView.showIn && !xoverView.showOut);
        xoverView.updateSpectrum();
        xoverView.repaint();

        btnTrIn.setActive   (transferView.source == 0);
        btnTrBand.setActive (transferView.source >= 1 && transferView.source <= 5);
        btnTrOut.setActive  (transferView.source == 6);
        btnTrBand.setText   ("BAND " + juce::String (activeTab < 5 ? (activeTab + 1) : 1));
        btnTrCurve.setActive (transferView.mode == 0);
        btnTrHist.setActive  (transferView.mode == 1);
        btnTrHisto.setActive (transferView.mode == 2);
        transferView.pushTelemetry();
        transferView.repaint();

        repaint(); // lightweight refresh of readouts & GR pills
    }

    void selectTab (int t)
    {
        activeTab = juce::jlimit (0, 5, t);
        for (int i = 0; i < 6; ++i) tabBtns[i]->setActive (i == activeTab);
        const bool isBand = activeTab < 5;
        xoverView.selectedBand = isBand ? activeTab : -1;
        if (isBand && transferView.source >= 1 && transferView.source <= 5) transferView.source = activeTab + 1;

        pRatioBox.setVisible (isBand); pRatioSld.setVisible (isBand);
        pKneeBox.setVisible  (isBand); pKneeSld.setVisible  (isBand);
        pTypeBtn.setVisible  (isBand);
        pGainBox.setVisible  (isBand); pGainSld.setVisible  (isBand);
        pAtkBox.setVisible   (isBand); pAtkSld.setVisible   (isBand);
        pRelBox.setVisible   (isBand); pRelSld.setVisible   (isBand);

        for (int r = 0; r < 6; ++r)
            for (int b = 0; b < 5; ++b)
            {
                if (r == 2) matType[b]->setVisible (!isBand);
                else matBox[r][b]->setVisible (!isBand);
            }

        if (isBand)
        {
            pRatioBox.bindParam (proc.apvts, mb5::bandId (activeTab, "ratio"));
            pKneeBox.bindParam  (proc.apvts, mb5::bandId (activeTab, "knee"));
            pGainBox.bindParam  (proc.apvts, mb5::bandId (activeTab, "gain"));
            pAtkBox.bindParam   (proc.apvts, mb5::bandId (activeTab, "atk"));
            pRelBox.bindParam   (proc.apvts, mb5::bandId (activeTab, "rel"));
            pRatioSld.bindParam (proc.apvts, mb5::bandId (activeTab, "ratio"));
            pKneeSld.bindParam  (proc.apvts, mb5::bandId (activeTab, "knee"));
            pGainSld.bindParam  (proc.apvts, mb5::bandId (activeTab, "gain"));
            pAtkSld.bindParam   (proc.apvts, mb5::bandId (activeTab, "atk"));
            pRelSld.bindParam   (proc.apvts, mb5::bandId (activeTab, "rel"));
        }
        repaint();
    }

    void toggleHelp()
    {
        helpOverlay.setVisible (!helpOverlay.isVisible());
        if (helpOverlay.isVisible()) helpOverlay.toFront (true);
        repaint();
    }

    void showPresetMenu()
    {
        juce::PopupMenu menu;
        auto factory = proc.getFactoryPresetNames();
        for (int i = 0; i < factory.size(); ++i)
            menu.addItem (1 + i, factory[i], true, proc.currentPresetName == factory[i]);

        auto users = proc.getUserPresetNames();
        if (users.size() > 0)
        {
            menu.addSeparator();
            for (int i = 0; i < users.size(); ++i)
                menu.addItem (100 + i, users[i], true, proc.currentPresetName == users[i]);
            juce::PopupMenu delMenu;
            for (int i = 0; i < users.size(); ++i)
                delMenu.addItem (500 + i, users[i]);
            menu.addSeparator();
            menu.addSubMenu ("Delete User Preset", delMenu);
        }

        menu.showMenuAsync (juce::PopupMenu::Options().withTargetComponent (&btnPreset),
            [sp = juce::Component::SafePointer<MB5Editor> (this), users] (int r)
            {
                if (sp == nullptr || r == 0) return;
                if (r >= 1 && r < 100) sp->proc.loadFactoryPreset (r - 1);
                else if (r >= 100 && r < 500) sp->proc.loadUserPreset (users[r - 100]);
                else if (r >= 500) sp->proc.deleteUserPreset (users[r - 500]);
            });
    }

    void openSaveAsBox()
    {
        saveAsEd = std::make_unique<juce::TextEditor>();
        saveAsEd->setBounds (btnPreset.getBounds());
        saveAsEd->setFont (mb5ui::uiFont (11.5f));
        saveAsEd->setColour (juce::TextEditor::backgroundColourId, juce::Colour (0xff0c1015));
        saveAsEd->setColour (juce::TextEditor::textColourId, juce::Colours::white);
        saveAsEd->setColour (juce::TextEditor::outlineColourId, mb5ui::kCyan);
        saveAsEd->setText (proc.currentPresetName, false);
        saveAsEd->onReturnKey = [this]()
        {
            if (saveAsEd) proc.saveUserPreset (saveAsEd->getText());
            closeSaveAs();
        };
        saveAsEd->onEscapeKey = [this]() { closeSaveAs(); };
        saveAsEd->onFocusLost = [this]() { closeSaveAs(); };
        addAndMakeVisible (*saveAsEd);
        saveAsEd->grabKeyboardFocus();
        saveAsEd->selectAll();
    }

    void closeSaveAs()
    {
        juce::MessageManager::callAsync ([sp = juce::Component::SafePointer<MB5Editor> (this)]()
        {
            if (sp != nullptr) { sp->saveAsEd.reset(); sp->repaint(); }
        });
    }

    MB5Processor& proc;
    int activeTab = 1;
    float inPkHold = -100.0f, outPkHold = -100.0f, truePkHold = -100.0f;
    juce::Rectangle<int> inReadoutRect, outReadoutRect;

    // Header
    mb5ui::FlatBtn btnBypass { "BYPASS", juce::Colour (0xff5a1e1a), mb5ui::kRed, juce::Colours::white };
    mb5ui::FlatBtn btnUndo   { "Undo",   mb5ui::kBlueBg, mb5ui::kBlueEdge, mb5ui::kText };
    mb5ui::FlatBtn btnRedo   { "Redo",   mb5ui::kBlueBg, mb5ui::kBlueEdge, mb5ui::kText };
    mb5ui::FlatBtn btnReset  { "Reset",  mb5ui::kBlueBg, mb5ui::kBlueEdge, mb5ui::kText };
    std::unique_ptr<mb5ui::FlatBtn> slotBtns[4];
    mb5ui::FlatBtn btnPreset { "Default - Guitar Palm Mute  v", mb5ui::kPanel, mb5ui::kBorder, mb5ui::kText };
    mb5ui::FlatBtn btnSave   { "S", mb5ui::kBlueBg, mb5ui::kBlueEdge, mb5ui::kText };
    mb5ui::FlatBtn btnAdd    { "+", mb5ui::kBlueBg, mb5ui::kBlueEdge, mb5ui::kText };
    mb5ui::FlatBtn btnDelta  { "DELTA", juce::Colour (0xff3a424e), mb5ui::kMuted, juce::Colours::white };
    mb5ui::FlatBtn btnDeltaMode { "RMS / LUFS", juce::Colour (0xff232a34), mb5ui::kBorder, mb5ui::kMuted };
    mb5ui::FlatBtn btnHelp   { "? HELP", mb5ui::kAmberBg, mb5ui::kAmber, mb5ui::kAmber };
    std::unique_ptr<juce::TextEditor> saveAsEd;

    // INPUT
    mb5ui::NumBox inThrBox    { -60.0f, 0.0f, -18.0f, 0.1f, [] (float v) { return mb5ui::fmtDb (v); } };
    mb5ui::MeterView inMeter;
    mb5ui::FlatBtn inMeterModeBtn { "RMS", mb5ui::kBlueBg, mb5ui::kBlueEdge, mb5ui::kText };
    mb5ui::FlatBtn btnInOn   { "On",   mb5ui::kBlueBg, mb5ui::kBlueEdge, juce::Colours::white };
    mb5ui::FlatBtn btnInAuto { "Auto", mb5ui::kBlueBg, mb5ui::kCyan, juce::Colours::white };
    mb5ui::NumBox inTargetBox { -48.0f, -6.0f, -18.0f, 0.1f, [] (float v) { return mb5ui::fmtDb (v); } };
    mb5ui::NumBox inRatioBox  { 1.0f, 20.0f, 2.5f, 0.1f, [] (float v) { return juce::String (v, 1) + " : 1"; } };
    mb5ui::NumBox inAtkBox    { 1.0f, 200.0f, 25.0f, 0.5f, [] (float v) { return juce::String (v, 1) + " ms"; } };
    mb5ui::NumBox inRelBox    { 20.0f, 1000.0f, 250.0f, 1.0f, [] (float v) { return juce::String (v, 0) + " ms"; } };
    mb5ui::NumBox inGainBox   { -24.0f, 24.0f, 0.0f, 0.1f, [] (float v) { return mb5ui::fmtDb (v, true); } };

    // ALL THRESH / LINK
    mb5ui::FlatBtn btnLink { "LINK", mb5ui::kAmberBg, mb5ui::kAmber, mb5ui::kAmber };
    mb5ui::FlatSlider allThrSlider { mb5ui::kAmber };
    mb5ui::NumBox allThrBox { -60.0f, 0.0f, -14.0f, 0.1f, [] (float v) { return mb5ui::fmtDb (v); } };

    // 5 BANDS
    std::unique_ptr<mb5ui::NumBox> bThrBox[5], bGainBox[5];
    std::unique_ptr<mb5ui::MeterView> bMeter[5];
    std::unique_ptr<mb5ui::FlatBtn> bSoloBtn[5], bBypBtn[5];

    // CROSSOVER & SPECTRUM
    mb5ui::CrossoverView xoverView;
    mb5ui::FlatBtn btnSpecIn  { "IN",  mb5ui::kBlueBg, mb5ui::kBlueEdge, juce::Colours::white };
    mb5ui::FlatBtn btnSpecOut { "OUT", mb5ui::kBlueBg, mb5ui::kBlueEdge, juce::Colours::white };
    mb5ui::FlatBtn btnSpecOff { "OFF", juce::Colour (0xff4a2523), mb5ui::kRedMuted, mb5ui::kText };
    std::unique_ptr<mb5ui::NumBox> xoBox[4];

    // TRANSFER CURVE
    mb5ui::TransferView transferView;
    mb5ui::FlatBtn btnTrIn    { "IN",      mb5ui::kBlueBg, mb5ui::kBlueEdge, juce::Colours::white };
    mb5ui::FlatBtn btnTrBand  { "BAND 2",  mb5ui::kBlueBg, mb5ui::kCyan,     juce::Colours::white };
    mb5ui::FlatBtn btnTrOut   { "OUT",     mb5ui::kBlueBg, mb5ui::kBlueEdge, juce::Colours::white };
    mb5ui::FlatBtn btnTrCurve { "CURVE",   mb5ui::kBlueBg, mb5ui::kCyan,     juce::Colours::white };
    mb5ui::FlatBtn btnTrHist  { "HIST",    mb5ui::kBlueBg, mb5ui::kCyan,     juce::Colours::white };
    mb5ui::FlatBtn btnTrHisto { "HISTORY", mb5ui::kBlueBg, mb5ui::kCyan,     juce::Colours::white };

    // TABS & PARAMS
    std::unique_ptr<mb5ui::FlatBtn> tabBtns[6];
    mb5ui::NumBox pRatioBox { 1.0f, 20.0f, 2.0f, 0.1f, [] (float v) { return juce::String (v, 1) + " : 1"; } };
    mb5ui::NumBox pKneeBox  { 0.0f, 24.0f, 10.0f, 0.5f, [] (float v) { return juce::String (v, 1) + " dB"; } };
    mb5ui::FlatBtn pTypeBtn { "RMS", mb5ui::kBlueBg, mb5ui::kBlueEdge, juce::Colours::white };
    mb5ui::NumBox pGainBox  { -24.0f, 24.0f, 0.0f, 0.1f, [] (float v) { return mb5ui::fmtDb (v, true); } };
    mb5ui::NumBox pAtkBox   { 0.1f, 200.0f, 15.0f, 0.1f, [] (float v) { return juce::String (v, 1) + " ms"; } };
    mb5ui::NumBox pRelBox   { 10.0f, 2000.0f, 200.0f, 1.0f, [] (float v) { return juce::String (v, 0) + " ms"; } };
    mb5ui::FlatSlider pRatioSld, pKneeSld, pGainSld, pAtkSld, pRelSld;
    mb5ui::FlatBtn btnTcr   { "On", mb5ui::kBlueBg, mb5ui::kCyan, juce::Colours::white };
    mb5ui::NumBox pRmsWinBox { 10.0f, 500.0f, 100.0f, 1.0f, [] (float v) { return juce::String (v, 0) + " ms"; } };
    std::unique_ptr<mb5ui::NumBox> matBox[6][5];
    std::unique_ptr<mb5ui::FlatBtn> matType[5];

    // OUTPUT
    mb5ui::NumBox outThrBox   { -60.0f, 0.0f, -12.0f, 0.1f, [] (float v) { return mb5ui::fmtDb (v); } };
    mb5ui::MeterView outMeter;
    mb5ui::FlatBtn outMeterModeBtn { "RMS", mb5ui::kBlueBg, mb5ui::kBlueEdge, mb5ui::kText };
    mb5ui::FlatBtn btnOutComp  { "Comp",  mb5ui::kBlueBg, mb5ui::kBlueEdge, juce::Colours::white };
    mb5ui::FlatBtn btnOutLimit { "Limit", mb5ui::kBlueBg, mb5ui::kCyan,     juce::Colours::white };
    mb5ui::FlatBtn btnOutMatch { "Match", mb5ui::kBlueBg, mb5ui::kBlueEdge, juce::Colours::white };
    mb5ui::NumBox outRatioBox { 1.0f, 20.0f, 2.0f, 0.1f, [] (float v) { return juce::String (v, 1) + " : 1"; } };
    mb5ui::NumBox outAtkBox   { 0.1f, 200.0f, 20.0f, 0.5f, [] (float v) { return juce::String (v, 1) + " ms"; } };
    mb5ui::NumBox outRelBox   { 10.0f, 2000.0f, 180.0f, 1.0f, [] (float v) { return juce::String (v, 0) + " ms"; } };
    mb5ui::NumBox outCeilBox  { -12.0f, 0.0f, -1.0f, 0.1f, [] (float v) { return mb5ui::fmtDb (v); } };
    mb5ui::NumBox outGainBox  { -24.0f, 24.0f, 0.0f, 0.1f, [] (float v) { return mb5ui::fmtDb (v, true); } };

    // Help overlay
    mb5ui::HelpOverlay helpOverlay;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (MB5Editor)
};

juce::AudioProcessorEditor* MB5Processor::createEditor() { return new MB5Editor (*this); }
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new MB5Processor(); }

/*
 * MB5 - 5-Band RMS Compressor
 * Author: RMK Mykolaiv
 * Code assistance: Gemini
 * Inspired by Sonitus Multiband
 * License: GPL-3.0-or-later
 */
