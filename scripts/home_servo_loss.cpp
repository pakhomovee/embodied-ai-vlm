// Offline only. Each row holds command, gravity, reset, sample weight,
// encoder, distal gravity. Only the loss reads the encoder. Check the
// resulting coefficients by replaying commands in the full PhysX scene.
#include <algorithm>
#include <cmath>

template <bool refined>
double evaluate(int n, const double *x, const double *p, double tau) {
    const int lag = int(p[0]);
    const double frac = p[0] - lag;
    double rotor = 0, cmd = 0, speed = 0, start = 0, q = 0, dq = 0;
    double score = 0, den = 0;
    int reset = 0;
    for (int i = 0; i < n; ++i, x += 6) {
        if (x[2]) {
            start = rotor = cmd = q = x[0];
            speed = dq = 0;
            reset = i;
        }
        auto sample = [&]() {
            if (x[3] > 0) {
                double e = q - x[4];
                score += x[3] * (std::sqrt(e*e+0.01)-0.1);
                den += x[3];
            }
        };
        // The replay samples the state *before* stepping the drive.
        // Preserve the original fit's timing for reproducibility.
        if constexpr (refined) sample();
        double delayed = start;
        if (i-reset > lag) {
            delayed = x[-6*lag] * (1-frac) + x[-6*lag-6] * frac;
        } else if (refined && i-reset == lag) {
            delayed = x[-6*lag] * (1-frac) + start * frac;
        }
        double dc = (delayed - cmd) * p[1];
        cmd += dc;
        double slip = refined ? std::min(1., std::abs(dc) / p[2])
                              : std::abs(dc) / (std::abs(dc) + p[2]);
        double flex = p[3]*x[1] + p[4]*x[5];
        double width = (p[5] + p[6]*std::abs(x[1])) * (1-p[7]*slip);
        double err = cmd + p[8] - flex*(1+p[9]*slip) - rotor + p[10]*speed;
        speed = (err - std::clamp(err, -width, width)) * p[11];
        rotor += speed;
        if constexpr (refined) {
            // Implicit position and velocity response from drive_response().
            double gap = rotor - q;
            q += p[12]*gap + p[13]*dq;
            dq = p[14]*gap + p[15]*dq;
        } else {
            q += (rotor-q) / (tau*240+1);
            sample();
        }
    }
    return score / den;
}

extern "C" double loss(int n, const double *x, const double *p, double tau) {
    return evaluate<false>(n, x, p, tau);
}

extern "C" double refined_loss(int n, const double *x, const double *p, double tau) {
    return evaluate<true>(n, x, p, tau);
}
