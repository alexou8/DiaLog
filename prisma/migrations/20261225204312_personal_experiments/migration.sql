-- CreateEnum
CREATE TYPE "ExperimentStatus" AS ENUM ('ACTIVE', 'COMPLETED', 'ENDED_EARLY');

-- CreateEnum
CREATE TYPE "ExperimentArm" AS ENUM ('HABIT', 'USUAL');

-- CreateEnum
CREATE TYPE "ExperimentAdherence" AS ENUM ('FOLLOWED', 'NOT_FOLLOWED');

-- CreateTable
CREATE TABLE "Experiment" (
    "id" TEXT NOT NULL,
    "userId" TEXT NOT NULL,
    "habitId" TEXT NOT NULL,
    "blocks" INTEGER NOT NULL,
    "seed" INTEGER NOT NULL,
    "startDay" TEXT NOT NULL,
    "endDay" TEXT NOT NULL,
    "timezone" TEXT NOT NULL,
    "mealType" "MealType" NOT NULL,
    "plan" JSONB NOT NULL,
    "createdAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "status" "ExperimentStatus" NOT NULL DEFAULT 'ACTIVE',
    "activeKey" TEXT,
    "endedAt" TIMESTAMP(3),
    "result" JSONB,
    "updatedAt" TIMESTAMP(3) NOT NULL,

    CONSTRAINT "Experiment_pkey" PRIMARY KEY ("id")
);

-- CreateTable
CREATE TABLE "ExperimentDay" (
    "id" TEXT NOT NULL,
    "experimentId" TEXT NOT NULL,
    "blockIndex" INTEGER NOT NULL,
    "position" INTEGER NOT NULL,
    "dayKey" TEXT NOT NULL,
    "arm" "ExperimentArm" NOT NULL,
    "adherence" "ExperimentAdherence",

    CONSTRAINT "ExperimentDay_pkey" PRIMARY KEY ("id")
);

-- CreateIndex
CREATE UNIQUE INDEX "Experiment_activeKey_key" ON "Experiment"("activeKey");

-- CreateIndex
CREATE INDEX "Experiment_userId_createdAt_idx" ON "Experiment"("userId", "createdAt");

-- CreateIndex
CREATE UNIQUE INDEX "ExperimentDay_experimentId_dayKey_key" ON "ExperimentDay"("experimentId", "dayKey");

-- CreateIndex
CREATE UNIQUE INDEX "ExperimentDay_experimentId_blockIndex_position_key" ON "ExperimentDay"("experimentId", "blockIndex", "position");

-- AddForeignKey
ALTER TABLE "Experiment" ADD CONSTRAINT "Experiment_userId_fkey" FOREIGN KEY ("userId") REFERENCES "User"("id") ON DELETE CASCADE ON UPDATE CASCADE;

-- AddForeignKey
ALTER TABLE "ExperimentDay" ADD CONSTRAINT "ExperimentDay_experimentId_fkey" FOREIGN KEY ("experimentId") REFERENCES "Experiment"("id") ON DELETE CASCADE ON UPDATE CASCADE;
