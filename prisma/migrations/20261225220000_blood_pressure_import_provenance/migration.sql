-- AlterTable
ALTER TABLE "BloodPressureMeasurement" ADD COLUMN     "externalId" TEXT,
ADD COLUMN     "importBatchId" TEXT,
ADD COLUMN     "rawPayload" JSONB;

-- AddForeignKey
ALTER TABLE "BloodPressureMeasurement" ADD CONSTRAINT "BloodPressureMeasurement_importBatchId_fkey" FOREIGN KEY ("importBatchId") REFERENCES "ImportBatch"("id") ON DELETE SET NULL ON UPDATE CASCADE;

