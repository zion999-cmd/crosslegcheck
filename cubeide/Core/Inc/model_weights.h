#ifndef MODEL_WEIGHTS_H
#define MODEL_WEIGHTS_H

#define MODEL_CLASSES 3
#define PCA_SIZE 6

static const float svm_weights[MODEL_CLASSES][PCA_SIZE] = {
  {3.917874f, -1.055829f, -1.297915f, 0.790541f, -0.018703f, -2.372488f},
  {1.297686f, -0.420878f, -0.118229f, 0.164693f, -0.381100f, -0.790258f},
  {4.031462f, 0.013295f, 0.254002f, -1.629104f, 0.863934f, 0.181371f},
};

static const float svm_bias[MODEL_CLASSES] = {-5.691662f,-0.687662f,6.050294f};

#endif
