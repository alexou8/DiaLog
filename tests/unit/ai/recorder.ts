import type { AIProvider, CompletionRequest, CompletionResult } from '@/lib/ai/provider';

/** A provider that keeps what it was sent and answers with a fixed reply. */
export class Recorder implements AIProvider {
  readonly id = 'recorder';
  readonly name = 'Recorder';
  sent = '';
  constructor(
    readonly isExternal: boolean,
    private readonly reply: Record<string, unknown> = {},
  ) {}
  available() {
    return true;
  }
  async complete(req: CompletionRequest): Promise<CompletionResult> {
    this.sent = req.system;
    return {
      json: {
        shortAnswer: 'There is not enough data to answer that yet.',
        detail: [],
        citedFindingIds: [],
        confidence: 'low',
        suggestedQuestionsForClinician: [],
        notEnoughData: true,
        ...this.reply,
      },
      providerId: this.id,
    };
  }
}
