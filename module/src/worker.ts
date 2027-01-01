/** What a page loads. The core computes in a worker of its own, so that this one can always answer. */
import { coreWorker } from './relay';
import { serve } from './serve';

serve(coreWorker());
