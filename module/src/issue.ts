import type { IssueCode } from '../../interface/protocol';

export { messageOf } from '../../interface/client';

export const issue = (code: IssueCode, message: string): Error => Object.assign(new Error(message), { name: code });
