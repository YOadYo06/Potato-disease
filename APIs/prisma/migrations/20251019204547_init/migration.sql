-- CreateTable
CREATE TABLE "Prediction" (
    "id" SERIAL NOT NULL,
    "filename" TEXT NOT NULL,
    "predicted_class" TEXT NOT NULL,
    "confidence" DOUBLE PRECISION NOT NULL,
    "createdAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT "Prediction_pkey" PRIMARY KEY ("id")
);
